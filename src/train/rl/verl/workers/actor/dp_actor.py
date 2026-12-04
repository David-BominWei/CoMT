# Copyright 2024 Bytedance Ltd. and/or its affiliates
# Copyright 2023-2024 SGLang Team
# Copyright 2025 ModelBest Inc. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""
Single Process Actor
"""

import logging
import os

import torch
from torch import nn
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
from torch.distributed.tensor import DTensor

import verl.utils.torch_functional as verl_F
from verl import DataProto
from verl.trainer.ppo.core_algos import agg_loss, get_policy_loss_fn, kl_penalty
from verl.utils.attention_utils import index_first_axis, pad_input, rearrange, unpad_input
from verl.utils.device import get_device_id, get_device_name
from verl.utils.fsdp_utils import FSDPModule, fsdp2_clip_grad_norm_
from verl.utils.profiler import GPUMemoryLogger
from verl.utils.py_functional import append_to_dict
from verl.utils.seqlen_balancing import prepare_dynamic_batch, restore_dynamic_batch
from verl.utils.torch_functional import logprobs_from_logits
from verl.utils.ulysses import gather_outputs_and_unpad, ulysses_pad, ulysses_pad_and_slice_inputs
from verl.workers.actor import BasePPOActor
from verl.workers.config import ActorConfig
from comt_rl.actor_mixin import CoMTActorMixin

__all__ = ["DataParallelPPOActor"]

logger = logging.getLogger(__file__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "WARN"))


class DataParallelPPOActor(CoMTActorMixin, BasePPOActor):
    """FSDP DataParallel PPO Actor or Ref worker

    Args:
        config (ActorConfig): Actor config
        actor_module (nn.Module): Actor or ref module
        actor_optimizer (torch.optim.Optimizer, optional): Actor optimizer. Defaults to None.
    """

    def __init__(self, config: ActorConfig, actor_module: nn.Module, actor_optimizer: torch.optim.Optimizer = None):
        """When optimizer is None, it is Reference Policy"""
        super().__init__(config)
        self.actor_module = actor_module
        self.actor_optimizer = actor_optimizer
        role = "Ref" if actor_optimizer is None else "Actor"

        self.use_remove_padding = self.config.get("use_remove_padding", False)
        if torch.distributed.get_rank() == 0:
            print(f"{role} use_remove_padding={self.use_remove_padding}")
        self.use_fused_kernels = self.config.get("use_fused_kernels", False)
        if torch.distributed.get_rank() == 0:
            print(f"{role} use_fused_kernels={self.use_fused_kernels}")

        self.ulysses_sequence_parallel_size = self.config.ulysses_sequence_parallel_size
        self.use_ulysses_sp = self.ulysses_sequence_parallel_size > 1

        if self.config.entropy_from_logits_with_chunking:
            entropy_from_logits = verl_F.entropy_from_logits_with_chunking
        else:
            entropy_from_logits = verl_F.entropy_from_logits

        self.compute_entropy_from_logits = (
            torch.compile(entropy_from_logits, dynamic=True)
            if self.config.get("use_torch_compile", True)  #  use torch compile by default
            else entropy_from_logits
        )
        self.device_name = get_device_name()

        assert self.config.dtype in ["float16", "float32", "bfloat16"]
        if self.config.dtype == "float16":
            from torch.distributed.fsdp.sharded_grad_scaler import ShardedGradScaler
            self.scaler = ShardedGradScaler(growth_interval=400)
        else:
            self.scaler = None
    
    def _maybe_pad_auxiliary_token_type_ids(self, type_ids, target_len):
        current_len = type_ids.shape[-1]
        if current_len < target_len:
            padding_len = target_len - current_len
            pad_tensor = torch.zeros(
                (type_ids.shape[0], padding_len), dtype=type_ids.dtype, device=type_ids.device
            )
            type_ids = torch.cat([type_ids, pad_tensor], dim=-1)
        elif current_len > target_len:
            raise ValueError(
                f"token_type_ids length {current_len} is greater than input_ids length {target_len}"
            )
        return type_ids

    def _forward_micro_batch(
        self, micro_batch, temperature, calculate_entropy=False, capture_hidden=False
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Returns:
            entropy: # (bs, response_len)
            log_probs: # (bs, response_len)
        """
        response_length = micro_batch["responses"].size(-1)
        multi_modal_inputs = {}
        if "multi_modal_inputs" in micro_batch.keys():
            from verl.utils.model import extract_multi_modal_inputs
            # (forward data) here we collect the multi_modal_inputs from the micro_batch
            # to concatenate them together.
            # no token_type_ids in multi_modal_inputs because we hacked it
            multi_modal_inputs = extract_multi_modal_inputs(micro_batch["multi_modal_inputs"])

        # with torch.autocast(device_type=self.device_name, dtype=torch.bfloat16):
        from verl.utils.torch_dtypes import PrecisionType
        torch_dtype = PrecisionType.to_dtype(self.config.dtype)
        with torch.autocast(device_type=self.device_name, dtype=torch_dtype):
            input_ids = micro_batch["input_ids"]
            batch_size, seqlen = input_ids.shape
            attention_mask = micro_batch["attention_mask"]
            position_ids = micro_batch["position_ids"]
            entropy = None
            if position_ids.dim() == 3:  # qwen2vl mrope
                position_ids = position_ids.transpose(0, 1)  # (bsz, 4, seqlen) -> (4, bsz, seqlen)
            if 'token_type_ids' in micro_batch:
                token_type_ids = self._maybe_pad_auxiliary_token_type_ids(
                    micro_batch["token_type_ids"], input_ids.shape[-1]
                )

            if 'mm_token_type_ids' in micro_batch:
                mm_token_type_ids = self._maybe_pad_auxiliary_token_type_ids(
                    micro_batch["mm_token_type_ids"], input_ids.shape[-1]
                )

            if self.use_remove_padding:
                input_ids_rmpad, indices, cu_seqlens, *_ = unpad_input(
                    input_ids.unsqueeze(-1), attention_mask
                )  # input_ids_rmpad (total_nnz, ...)
                input_ids_rmpad = input_ids_rmpad.transpose(0, 1)  # (1, total_nnz)
                if 'token_type_ids' in micro_batch:
                    token_type_ids_rmpad, indices, cu_seqlens, *_ = unpad_input(
                        token_type_ids.unsqueeze(-1), attention_mask
                    )  # token_type_ids_rmpad (total_nnz, ...)
                    token_type_ids_rmpad = token_type_ids_rmpad.transpose(0, 1)  # (1, total_nnz)
                
                if 'mm_token_type_ids' in micro_batch:
                    mm_token_type_ids_rmpad, indices, cu_seqlens, *_ = unpad_input(
                        mm_token_type_ids.unsqueeze(-1), attention_mask
                    )  # mm_token_type_ids_rmpad (total_nnz, ...)
                    mm_token_type_ids_rmpad = mm_token_type_ids_rmpad.transpose(0, 1)  # (1, total_nnz)
                

                # unpad the position_ids to align the rotary
                # here we prepare the packed position_ids for the model.
                if position_ids.dim() == 3:
                    position_ids_rmpad = (
                        index_first_axis(rearrange(position_ids, "c b s ... -> (b s) c ..."), indices)
                        .transpose(0, 1)
                        .unsqueeze(1)
                    )  # (4, bsz, seqlen) -> (4, 1, bsz * seqlen)
                else:
                    position_ids_rmpad = index_first_axis(
                        rearrange(position_ids.unsqueeze(-1), "b s ... -> (b s) ..."), indices
                    ).transpose(0, 1)

                if "image_bound" in multi_modal_inputs:
                    from verl.utils.dataset.vision_utils import process_multi_modal_inputs_for_minicpmo

                    multi_modal_inputs = process_multi_modal_inputs_for_minicpmo(
                        input_ids, attention_mask, position_ids, cu_seqlens, multi_modal_inputs
                    )

                # for compute the log_prob
                input_ids_rmpad_rolled = torch.roll(input_ids_rmpad, shifts=-1, dims=1)  # (1, total_nnz)

                # pad and slice the inputs if sp > 1
                if self.use_ulysses_sp:
                    is_vlm_model = hasattr(
                        getattr(self.actor_module, "module", self.actor_module).config, "vision_config"
                    )
                    if is_vlm_model:
                        # vlm model's inputs will be sliced after embedding
                        input_ids_rmpad, position_ids_rmpad, pad_size = ulysses_pad(
                            input_ids_rmpad,
                            position_ids_rmpad=position_ids_rmpad,
                            sp_size=self.ulysses_sequence_parallel_size,
                        )
                    else:
                        input_ids_rmpad, position_ids_rmpad, pad_size = ulysses_pad_and_slice_inputs(
                            input_ids_rmpad,
                            position_ids_rmpad=position_ids_rmpad,
                            sp_size=self.ulysses_sequence_parallel_size,
                        )
                    input_ids_rmpad_rolled, _, _ = ulysses_pad_and_slice_inputs(
                        input_ids_rmpad_rolled,
                        position_ids_rmpad=None,
                        sp_size=self.ulysses_sequence_parallel_size,
                    )

                input_ids_rmpad_rolled = input_ids_rmpad_rolled.squeeze(0)  # ((total_nnz / sp) + pad)

                # only pass input_ids and position_ids to enable flash_attn_varlen
                extra_args = {}
                extra_args["cu_seqlens"] = cu_seqlens
                if self.use_fused_kernels:
                    extra_args["temperature"] = temperature
                    extra_args["return_dict"] = True
                guard_spec = self._comt_guard_spec(micro_batch, indices, seqlen)   # [CoMT] comt.guard_renorm
                if guard_spec is not None:
                    if self.use_ulysses_sp:
                        raise NotImplementedError("comt.guard_renorm does not support Ulysses sequence parallelism")
                    if self.use_fused_kernels:
                        extra_args["comt_guard"] = guard_spec   # applied inside the fused head (lm_head is gathered there)
                # (forward data) here we set token_type_ids if available
                if 'token_type_ids' in micro_batch:
                    extra_args["token_type_ids"] = token_type_ids_rmpad

                if 'mm_token_type_ids' in micro_batch:
                    extra_args["mm_token_type_ids"] = mm_token_type_ids_rmpad

                # (forward data) here we get use cache == false
                # (forward data) here we set attn mask to None
                hook = None
                if capture_hidden:
                    def _grab(_m, _i, out):
                        self._comt_hidden = out[0] if out.dim() == 3 else out      # [nnz, H]
                        self._comt_hidden_full = out   # [v2.20 probe] the tensor on the loss path (the [0] view above is its child, not its ancestor)
                    hook = self._comt_norm_module().register_forward_hook(_grab)
                    self._comt_ids, self._comt_cu = input_ids_rmpad.squeeze(0), cu_seqlens
                try:
                    output = self.actor_module(
                        input_ids=input_ids_rmpad,
                        attention_mask=None,
                        position_ids=position_ids_rmpad,
                        **multi_modal_inputs,
                        use_cache=False,
                        **extra_args,
                    )  # prevent model thinks we are generating
                finally:
                    if hook is not None:
                        hook.remove()

                if self.use_fused_kernels:
                    log_probs = output.log_probs.squeeze(0)  # (total_nnz,)
                    entropy_rmpad = output.entropy.squeeze(0)  # (total_nnz,)

                else:
                    logits_rmpad = output.logits.squeeze(0)  # (total_nnz, vocab_size)
                    logits_rmpad.div_(temperature)

                    # if use_sp: ((total_nnz / sp) + pad) ; if not use_sp: (batch, seqlen)
                    inplace_backward = True
                    if calculate_entropy or guard_spec is not None:
                        inplace_backward = False
                    log_probs = logprobs_from_logits(
                        logits=logits_rmpad,
                        labels=input_ids_rmpad_rolled,
                        inplace_backward=inplace_backward,
                    )

                    # compute entropy
                    entropy_rmpad = None
                    if calculate_entropy:
                        if not self.config.entropy_checkpointing:
                            entropy_rmpad = self.compute_entropy_from_logits(logits_rmpad)  # ((total_nnz / sp) + pad)
                        else:
                            entropy_rmpad = torch.utils.checkpoint.checkpoint(
                                self.compute_entropy_from_logits, logits_rmpad
                            )
                    if guard_spec is not None:   # [CoMT] comt.guard_renorm on the materialized logits
                        from comt_rl.guard_rules import renorm
                        rows = guard_spec["rows"]
                        log_probs, entropy_rmpad = renorm(log_probs, entropy_rmpad, rows, logits_rmpad[rows][:, guard_spec["U"]],
                                                          logits_rmpad[rows, input_ids_rmpad_rolled[rows]],
                                                          guard_spec["member"], guard_spec["only"])

                # gather log_prob if sp > 1
                if self.use_ulysses_sp:
                    # gather and unpad for the ulysses sp
                    log_probs = gather_outputs_and_unpad(
                        log_probs,
                        gather_dim=0,
                        unpad_dim=0,
                        padding_size=pad_size,
                    )
                    if calculate_entropy:
                        entropy_rmpad = gather_outputs_and_unpad(
                            entropy_rmpad,
                            gather_dim=0,
                            unpad_dim=0,
                            padding_size=pad_size,
                        )
                # pad back to (bsz, seqlen)
                if calculate_entropy:
                    full_entropy = pad_input(
                        hidden_states=entropy_rmpad.unsqueeze(-1),
                        indices=indices,
                        batch=batch_size,
                        seqlen=seqlen,
                    )
                full_log_probs = pad_input(
                    hidden_states=log_probs.unsqueeze(-1),
                    indices=indices,
                    batch=batch_size,
                    seqlen=seqlen,
                )

                # only return response part:
                if calculate_entropy:
                    entropy = full_entropy.squeeze(-1)[:, -response_length - 1 : -1]  # (bsz, response_length)
                log_probs = full_log_probs.squeeze(-1)[:, -response_length - 1 : -1]  # (bsz, response_length)

            else:  # not using rmpad and no ulysses sp
                if getattr(self, "_comt_guard_renorm", False):
                    raise NotImplementedError("comt.guard_renorm needs use_remove_padding")
                extra_args = {}
                if self.use_fused_kernels:
                    extra_args["temperature"] = temperature
                    extra_args["return_dict"] = True
                if 'token_type_ids' in micro_batch:
                    extra_args["token_type_ids"] = token_type_ids
                if 'mm_token_type_ids' in micro_batch:
                    extra_args["mm_token_type_ids"] = mm_token_type_ids

                output = self.actor_module(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    position_ids=position_ids,
                    **multi_modal_inputs,
                    use_cache=False,
                    **extra_args,
                )  # prevent model thinks we are generating

                if self.use_fused_kernels:
                    log_probs = output.log_probs[:, -response_length - 1 : -1]
                    entropy = output.entropy[:, -response_length - 1 : -1]  # (bsz, response_length)

                else:
                    logits = output.logits

                    logits.div_(temperature)
                    logits = logits[:, -response_length - 1 : -1, :]  # (bsz, response_length, vocab_size)
                    log_probs = logprobs_from_logits(logits, micro_batch["responses"])
                    if calculate_entropy:
                        if not self.config.entropy_checkpointing:
                            entropy = verl_F.entropy_from_logits(logits)  # (bsz, response_length)
                        else:
                            entropy = torch.utils.checkpoint.checkpoint(verl_F.entropy_from_logits, logits)

            return entropy, log_probs

    def _optimizer_step(self):
        assert self.config.grad_clip is not None

        if self.scaler is not None:
            self.scaler.unscale_(self.actor_optimizer)
        if isinstance(self.actor_module, FSDP):
            grad_norm = self.actor_module.clip_grad_norm_(max_norm=self.config.grad_clip)
        elif isinstance(self.actor_module, FSDPModule):
            grad_norm = fsdp2_clip_grad_norm_(self.actor_module.parameters(), max_norm=self.config.grad_clip)
        else:
            grad_norm = torch.nn.utils.clip_grad_norm_(self.actor_module.parameters(), max_norm=self.config.grad_clip)

        if isinstance(grad_norm, DTensor):
            grad_norm = grad_norm.full_tensor()

        # v2.3 diagnostics (2026-10-27): count non-finite gradient steps (fp16: the scaler skips them silently; bf16: the
        # guarded branch below skips them) and expose the loss scale so a scaler collapse is visible. Logging only.
        self._nonfinite_steps = getattr(self, "_nonfinite_steps", 0) + int(not torch.isfinite(grad_norm))
        self._last_grad_scale = float(self.scaler.get_scale()) if self.scaler is not None else 1.0
        if not torch.isfinite(grad_norm) and torch.distributed.get_rank() == 0:
            bad = [n for n, p in self.actor_module.named_parameters()
                   if p.grad is not None and not torch.isfinite(p.grad).all()][:8]
            print(f"WARN: non-finite grad_norm={grad_norm} scale={self._last_grad_scale} "
                  f"(#{self._nonfinite_steps}) first bad params: {bad}", flush=True)

        # # if grad_norm is not finite, skip the update
        # if not torch.isfinite(grad_norm):
        #     print(f"WARN: rank {torch.distributed.get_rank()} grad_norm is not finite: {grad_norm}")
        #     self.actor_optimizer.zero_grad()
        # else:
        #     self.actor_optimizer.step()
        if self.scaler is not None:
            self.scaler.step(self.actor_optimizer)
            self.scaler.update()
        else:
            # if grad_norm is not finite, skip the update
            if not torch.isfinite(grad_norm):
                print(f"WARN: rank {torch.distributed.get_rank()} grad_norm is not finite: {grad_norm}")
                self.actor_optimizer.zero_grad()
            else:
                self.actor_optimizer.step()
        return grad_norm

    @GPUMemoryLogger(role="dp actor", logger=logger)
    def compute_log_prob(self, data: DataProto, calculate_entropy=False) -> torch.Tensor:
        """Compute the log probability of the responses given input_ids, attention_mask and position_ids

        Args:
            data (DataProto): a DataProto containing keys

                ``input_ids``: tensor of shape [batch_size, sequence_length]. torch.int64. Note that input_ids is the
                concatenation of prompt and response. Note that ``sequence_length = prompt_length + response_length``.

                ``attention_mask``: tensor of shape [batch_size, sequence_length]. torch.int64.

                ``position_ids``: tensor of shape [batch_size, sequence_length]. torch.int64.

                ``responses``:  tensor of shape [batch_size, response_length]. torch.int64.

        Returns:
            torch.Tensor: the log_prob tensor
        """
        # set to eval
        self.actor_module.eval()

        micro_batch_size = data.meta_info["micro_batch_size"]
        temperature = data.meta_info["temperature"]  # temperature must be in the data.meta_info to avoid silent error
        # [CoMT] comt.guard_renorm (set by the trainer): the policy, not the reference teacher, is scored under the guard
        self._comt_guard_renorm = bool(data.meta_info.get("comt_guard_renorm", False)) and self.actor_optimizer is not None
        use_dynamic_bsz = data.meta_info["use_dynamic_bsz"]
        has_multi_modal_inputs = "multi_modal_inputs" in data.non_tensor_batch.keys()
        select_keys = ["responses", "input_ids", "attention_mask", "position_ids"]
        if "token_type_ids" in data.batch.keys():
            select_keys.append("token_type_ids")
        else:
            # print("[error in compute_log_prob] token_type_ids not found")
            pass
        
        if "mm_token_type_ids" in data.batch.keys():
            select_keys.append("mm_token_type_ids")
        else:
            pass
            # print("[error in compute_log_prob] mm_token_type_ids not found")
        non_tensor_select_keys = ["multi_modal_inputs"] if has_multi_modal_inputs else []
        # [CoMT] decode-and-verify quality of the global blocks (reward v2.5 top-up): only when the worker asks for it
        # (actor pass, never the reference pass) and the grounding service supplied per-sample teacher targets
        comt_aux = None
        self._comt_quality = None
        if data.meta_info.get("comt_quality", False) and "comt_target_path" in data.non_tensor_batch:
            comt_aux = self._comt_aux_init()
            if comt_aux is not None:
                non_tensor_select_keys += [k for k in ("comt_target_path", "comt_mask_path", "comt_image") if k in data.non_tensor_batch]
                comt_aux.onload()

        data = data.select(batch_keys=select_keys, non_tensor_batch_keys=non_tensor_select_keys)

        if use_dynamic_bsz:
            max_token_len = data.meta_info["max_token_len"] * self.ulysses_sequence_parallel_size
            micro_batches, batch_idx_list = prepare_dynamic_batch(data, max_token_len=max_token_len)
        else:
            micro_batches = data.split(micro_batch_size)

        log_probs_lst = []
        entropy_lst = []
        q_lst = {}
        for micro_batch in micro_batches:
            micro_batch = micro_batch.to(get_device_id())
            model_inputs = {**micro_batch.batch, **micro_batch.non_tensor_batch}
            with torch.no_grad():
                entropy, log_probs = self._forward_micro_batch(
                    model_inputs, temperature=temperature, calculate_entropy=calculate_entropy,
                    capture_hidden=comt_aux is not None,
                )
                if comt_aux is not None:
                    want_tok = os.environ.get("COMT_TOK_ADV", "0") == "1"
                    q = comt_aux.quality(self._comt_hidden, self._comt_ids, self._comt_cu, list(model_inputs["comt_target_path"]),
                                         list(model_inputs.get("comt_mask_path", [])), list(model_inputs.get("comt_image", [])), tok_q=want_tok)
                    # [tok-adv, 2026-10-24] per-token span quality is packed like the forward; ship it as [B, resp_len]
                    # only when COMT_TOK_ADV=1 (ray_trainer._comt_token_advantage consumes it), otherwise drop it so the
                    # shipped tensors are exactly the pre-existing per-sample ones
                    tp, tt = q.pop("tok_packed", None), q.pop("tok_type_packed", None)
                    if tp is not None and want_tok:
                        from comt_rl.actor_aux import unpack_packed_to_response
                        rl = micro_batch.batch["responses"].shape[1]
                        q["tok"] = unpack_packed_to_response(tp, self._comt_cu, micro_batch.batch["attention_mask"], rl, float("nan"))
                        q["tok_type"] = unpack_packed_to_response(tt, self._comt_cu, micro_batch.batch["attention_mask"], rl, 0)
                    for k, v in q.items():
                        q_lst.setdefault(k, []).append(v)
                    self._comt_hidden = None
            log_probs_lst.append(log_probs)
            if calculate_entropy:
                entropy_lst.append(entropy)

        log_probs = torch.concat(log_probs_lst, dim=0)
        entropys = None
        if calculate_entropy:
            entropys = torch.concat(entropy_lst, dim=0)

        if use_dynamic_bsz:
            log_probs = restore_dynamic_batch(log_probs, batch_idx_list)
            if calculate_entropy:
                entropys = restore_dynamic_batch(entropys, batch_idx_list)

        if comt_aux is not None:
            qual = {k: torch.concat(v, dim=0) for k, v in q_lst.items()}
            if use_dynamic_bsz:
                qual = {k: restore_dynamic_batch(v, batch_idx_list) for k, v in qual.items()}
            self._comt_quality = {k: v.cpu() for k, v in qual.items()}
            comt_aux.offload()

        return log_probs, entropys

    @GPUMemoryLogger(role="dp actor", logger=logger)
    def update_policy(self, data: DataProto):
        # make sure we are in training mode
        self.actor_module.train()

        temperature = data.meta_info["temperature"]  # temperature must be in the data.meta_info to avoid silent error
        # [CoMT] comt.guard_renorm (set by the trainer): the policy, not the reference teacher, is scored under the guard
        self._comt_guard_renorm = bool(data.meta_info.get("comt_guard_renorm", False)) and self.actor_optimizer is not None

        select_keys = [
            "responses",
            "response_mask",
            "input_ids",
            "attention_mask",
            "position_ids",
            "old_log_probs",
            "advantages",
        ]
        if "token_type_ids" in data.batch.keys():
            select_keys.append("token_type_ids")
        else:
            pass
            # print("[error in dp actor] token_type_ids not found")
        
        if "mm_token_type_ids" in data.batch.keys():
            select_keys.append("mm_token_type_ids")
        else:
            pass
            # print("[error in dp actor] mm_token_type_ids not found")

        if self.config.use_kl_loss:
            select_keys.append("ref_log_prob")
            if "opd_mask" in data.batch.keys():          # [OPD, 2026-10-24] per-token mask for the KL-to-reference term
                select_keys.append("opd_mask")
        if self.config.tis_imp_ratio_cap > 0:
            assert "rollout_log_probs" in data.batch.keys(), (
                "Truncated Importance Sampling (TIS) requires to configure "
                "`actor_rollout_ref.rollout.calculate_log_probs=True` "
                "and is not currently supported in Server mode (agent loop)."
            )
            select_keys.append("rollout_log_probs")

        has_multi_modal_inputs = "multi_modal_inputs" in data.non_tensor_batch.keys()
        non_tensor_select_keys = ["multi_modal_inputs"] if has_multi_modal_inputs else []
        comt_aux = self._comt_aux_init()
        comt_keys = ["comt_target_path", "comt_mask_path", "comt_image"]
        if comt_aux is not None and all(k in data.non_tensor_batch for k in comt_keys):
            non_tensor_select_keys += comt_keys
        else:
            comt_aux = None

        data = data.select(batch_keys=select_keys, non_tensor_batch_keys=non_tensor_select_keys)
        if comt_aux is not None:
            comt_aux.onload()


        # Split to make minibatch iterator for updating the actor
        # See PPO paper for details. https://arxiv.org/abs/1707.06347
        mini_batches = data.split(self.config.ppo_mini_batch_size)

        on_policy = len(mini_batches) == 1 and self.config.ppo_epochs == 1

        metrics = {}
        for _ in range(self.config.ppo_epochs):
            for batch_idx, mini_batch in enumerate(mini_batches):
                if self.config.use_dynamic_bsz:
                    max_token_len = self.config.ppo_max_token_len_per_gpu * self.ulysses_sequence_parallel_size
                    micro_batches, _ = prepare_dynamic_batch(mini_batch, max_token_len=max_token_len)
                else:
                    self.gradient_accumulation = (
                        self.config.ppo_mini_batch_size // self.config.ppo_micro_batch_size_per_gpu
                    )
                    micro_batches = mini_batch.split(self.config.ppo_micro_batch_size_per_gpu)

                self.actor_optimizer.zero_grad()

                for mb_idx, micro_batch in enumerate(micro_batches):
                    micro_batch = micro_batch.to(get_device_id())
                    micro_batch_metrics = {}
                    model_inputs = {**micro_batch.batch, **micro_batch.non_tensor_batch}
                    response_mask = model_inputs["response_mask"]
                    old_log_prob = model_inputs["old_log_probs"]
                    rollout_log_probs = model_inputs["rollout_log_probs"] if self.config.tis_imp_ratio_cap > 0 else None
                    advantages = model_inputs["advantages"]

                    entropy_coeff = self.config.entropy_coeff
                    loss_agg_mode = self.config.loss_agg_mode

                    if self.config.use_dynamic_bsz:
                        loss_scale_factor = response_mask.shape[0] / self.config.ppo_mini_batch_size
                    else:
                        loss_scale_factor = 1 / self.gradient_accumulation

                    # all return: (bsz, response_length)
                    calculate_entropy = False
                    if entropy_coeff != 0:
                        calculate_entropy = True
                    entropy, log_prob = self._forward_micro_batch(
                        model_inputs, temperature=temperature, calculate_entropy=calculate_entropy,
                        capture_hidden=comt_aux is not None,
                    )

                    if on_policy:
                        old_log_prob = log_prob.detach()
                    else:
                        old_log_prob = model_inputs["old_log_probs"]

                    loss_mode = self.config.policy_loss.get("loss_mode", "vanilla")
                    # vanilla -> verl.trainer.ppo.core_algos.compute_policy_loss_vanilla
                    # gpg -> verl.trainer.ppo.core_algos.compute_policy_loss_gpg
                    # clip_cov -> verl.trainer.ppo.core_algos.compute_policy_loss_clip_cov
                    policy_loss_fn = get_policy_loss_fn(loss_mode)
                    pg_loss, pg_clipfrac, ppo_kl, pg_clipfrac_lower = policy_loss_fn(
                        old_log_prob=old_log_prob,
                        log_prob=log_prob,
                        advantages=advantages,
                        response_mask=response_mask,
                        loss_agg_mode=loss_agg_mode,
                        config=self.config,
                        rollout_log_probs=rollout_log_probs,
                    )

                    if entropy_coeff != 0:
                        entropy_loss = agg_loss(loss_mat=entropy.float(), loss_mask=response_mask, loss_agg_mode=loss_agg_mode)

                        # compute policy loss
                        policy_loss = pg_loss - entropy_loss * entropy_coeff
                    else:
                        policy_loss = pg_loss

                    if self.config.use_kl_loss:
                        ref_log_prob = model_inputs["ref_log_prob"]
                        # compute kl loss
                        kld = kl_penalty(
                            logprob=log_prob, ref_logprob=ref_log_prob, kl_penalty=self.config.kl_loss_type
                        )
                        if "opd_mask" in model_inputs:
                            # [OPD, 2026-10-24] on-policy distillation: the reference is a teacher and the term is restricted to
                            # the tokens the trainer marked (reasoning-domain prompts, no visual/forced tokens). Token-mean over
                            # the marked tokens of the micro-batch; micro-batches without any marked token contribute 0.
                            om = model_inputs["opd_mask"].to(kld.dtype)
                            kl_loss = (kld * om).sum() / om.sum().clamp(min=1.0)
                            micro_batch_metrics["actor/opd_tokens"] = float(om.sum().item())
                        else:
                            kl_loss = agg_loss(loss_mat=kld, loss_mask=response_mask, loss_agg_mode=loss_agg_mode)

                        kl_coef = self.config.kl_loss_coef
                        if "opd_mask" in model_inputs:   # [OPD schedule, 2026-10-24] the trainer's coefficient for this step, if scheduled
                            kl_coef = float(data.meta_info.get("opd_kl_coef", kl_coef))
                        policy_loss = policy_loss + kl_loss * kl_coef
                        micro_batch_metrics["actor/kl_loss"] = kl_loss.detach().item() * loss_scale_factor
                        micro_batch_metrics["actor/kl_coef"] = kl_coef

                    if self.config.use_dynamic_bsz:
                        # relative to the dynamic bsz
                        loss = policy_loss * loss_scale_factor
                    else:
                        loss = policy_loss * loss_scale_factor
                    if comt_aux is not None:
                        if os.environ.get("COMT_MASK_BACKBONE", "0") == "1":   # [v2.20] gradient-scale probe: |d loss/d hidden| of the policy loss, to set COMT_MASK_COEF against comt/hgrad_mask_norm
                            try:
                                gp, = torch.autograd.grad(loss, getattr(self, "_comt_hidden_full", self._comt_hidden), retain_graph=True)
                                micro_batch_metrics["comt/hgrad_policy_norm"] = float(gp.norm())
                            except Exception as exc:
                                micro_batch_metrics["comt/hgrad_policy_norm"] = float("nan"); print(f"[comt] hgrad probe skipped: {exc}")
                        aux, aux_metrics = comt_aux.compute(
                            self._comt_hidden, self._comt_ids, self._comt_cu,
                            list(model_inputs["comt_target_path"]), list(model_inputs["comt_mask_path"]),
                            list(model_inputs["comt_image"]), scale=loss_scale_factor,
                        )
                        loss_pol = loss
                        loss = loss + aux   # surrogate: carries the (already scaled) head-loss gradient into the LLM
                        # [v2.20] connectivity evidence for the backbone-coupled terms: the surrogate requires grad only if the hooked hidden
                        # states are in the autograd graph of this forward (then its backward reaches the backbone parameters)
                        aux_metrics["comt/aux_connected"] = float(bool(aux.requires_grad)); aux_metrics["comt/aux_abs"] = float(aux.detach().abs())
                        micro_batch_metrics.update(aux_metrics)
                        self._comt_hidden = None
                        # [v2.21, 2026-11-04] PARAMETER-level gradient probe (COMT_PGRAD_PROBE=1, default off; untested on a live run until the
                        # next launch): on the first micro-batch of every mini-batch (p.grad is zero there, so nothing has to be saved), two extra
                        # backward passes give |g_policy| and |g_aux| over the sharded parameters (the same clip_grad_norm_ collective the
                        # optimizer uses, max_norm=inf); the real combined backward below then gives |g_policy + g_aux|, hence the cosine.
                        # Reported separately from the hidden-state probe (comt/hgrad_*): comt/pgrad_policy_norm, comt/pgrad_aux_norm,
                        # comt/pgrad_ratio, comt/pgrad_cos. Costs two backward passes on one micro-batch per mini-batch.
                        if os.environ.get("COMT_PGRAD_PROBE", "0") == "1" and mb_idx == 0 and aux.requires_grad:
                            try:
                                loss_pol.backward(retain_graph=True)
                                g_pol = float(self._comt_total_grad_norm())
                                self.actor_optimizer.zero_grad()
                                aux.backward(retain_graph=True)
                                g_aux = float(self._comt_total_grad_norm())
                                self.actor_optimizer.zero_grad()
                                self._comt_pgrad = (g_pol, g_aux)
                                micro_batch_metrics["comt/pgrad_policy_norm"] = g_pol
                                micro_batch_metrics["comt/pgrad_aux_norm"] = g_aux
                                micro_batch_metrics["comt/pgrad_ratio"] = g_aux / max(g_pol, 1e-12)
                            except Exception as exc:
                                self._comt_pgrad = None
                                self.actor_optimizer.zero_grad()
                                print(f"[comt] pgrad probe skipped: {exc}", flush=True)
                    # loss.backward()
                    if self.scaler is not None:
                        self.scaler.scale(loss).backward()
                    else:
                        loss.backward()
                    if getattr(self, "_comt_pgrad", None) is not None:   # [v2.21] first micro-batch of the mini-batch: |g_pol + g_aux| -> cosine
                        try:
                            g_pol, g_aux = self._comt_pgrad; g_sum = float(self._comt_total_grad_norm())
                            micro_batch_metrics["comt/pgrad_sum_norm"] = g_sum
                            micro_batch_metrics["comt/pgrad_cos"] = (g_sum ** 2 - g_pol ** 2 - g_aux ** 2) / max(2.0 * g_pol * g_aux, 1e-12)
                        except Exception as exc:
                            print(f"[comt] pgrad cosine skipped: {exc}", flush=True)
                        self._comt_pgrad = None

                    micro_batch_metrics.update(
                        {
                            "actor/pg_loss": pg_loss.detach().item() * loss_scale_factor,
                            "actor/pg_clipfrac": pg_clipfrac.detach().item(),
                            "actor/ppo_kl": ppo_kl.detach().item(),
                            "actor/pg_clipfrac_lower": pg_clipfrac_lower.detach().item(),
                        }
                    )
                    append_to_dict(metrics, micro_batch_metrics)

                grad_norm = self._optimizer_step()
                mini_batch_metrics = {"actor/grad_norm": grad_norm.detach().item(),
                                      "actor/grad_nonfinite": float(not torch.isfinite(grad_norm)),
                                      "actor/grad_scale": getattr(self, "_last_grad_scale", 1.0)}
                if comt_aux is not None:
                    mini_batch_metrics["comt/head_grad_norm"] = comt_aux.step()
                    self._comt_updates += 1   # the heads are saved with the policy checkpoint (CoMTActorMixin.comt_save_heads)
                append_to_dict(metrics, mini_batch_metrics)
        self.actor_optimizer.zero_grad()
        if comt_aux is not None:
            comt_aux.offload()
        return metrics
