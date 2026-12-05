# Copyright 2025 HuggingFace Inc. and the LlamaFactory team.
#
# This code is inspired by the HuggingFace's transformers library.
# https://github.com/huggingface/transformers/blob/v4.40.0/src/transformers/trainer_seq2seq.py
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

import json
import inspect
import os
from importlib import import_module
from types import MethodType
from typing import TYPE_CHECKING, Any, Optional, Union

import numpy as np
import torch
from transformers import Seq2SeqTrainer
from typing_extensions import override

from llamafactory.extras import logging
from llamafactory.extras.constants import IGNORE_INDEX
from llamafactory.extras.packages import is_transformers_version_greater_than
from llamafactory.train.callbacks import SaveProcessorCallback
from llamafactory.train.fp8_utils import configure_fp8_environment, verify_fp8_status
from llamafactory.train.trainer_utils import compute_think_weighted_ce_loss, create_custom_optimizer, create_custom_scheduler

try:
    import wandb
except Exception:
    wandb = None


if TYPE_CHECKING:
    from torch.utils.data import Dataset
    from transformers import PreTrainedTokenizer, ProcessorMixin
    from transformers.trainer import PredictionOutput

    from llamafactory.hparams import FinetuningArguments, ModelArguments


logger = logging.get_logger(__name__)

SAM_START_TOKEN = "<|sam_start|>"
SAM_END_TOKEN = "<|sam_end|>"
# closes a SAM span whose probe found nothing. The model chooses it over <|sam_end|>
# from the pad hidden states alone -- no projection head runs at inference -- so it keeps its
# CE label, and every place that treats <|sam_end|> as *the* terminator has to accept it too.
SAM_EMPTY_TOKEN = "<|sam_empty|>"
SAM_PAD_TOKEN = "<|sam_pad|>"
DEPTH_START_TOKEN = "<|depth_start|>"
DEPTH_END_TOKEN = "<|depth_end|>"
DEPTH_PAD_TOKEN = "<|depth_pad|>"
DINO_START_TOKEN = "<|dino_start|>"
DINO_END_TOKEN = "<|dino_end|>"
DINO_PAD_TOKEN = "<|dino_pad|>"
VISUAL_TOKEN = "<|visual_token|>"


def _maybe_patch_qwen3_vl_rotary_embedding() -> bool:
    try:
        from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLTextRotaryEmbedding
    except Exception:
        return False

    if getattr(Qwen3VLTextRotaryEmbedding.forward, "_comt_broadcast_patch", False):
        return False

    @torch.no_grad()
    def patched_forward(self, x, position_ids):
        if position_ids.ndim == 2:
            position_ids = position_ids[None, ...].expand(3, position_ids.shape[0], -1)

        inv_freq_expanded = self.inv_freq[None, None, :, None].float()
        position_ids_expanded = position_ids[:, :, None, :].float()

        device_type = x.device.type if isinstance(x.device.type, str) and x.device.type != "mps" else "cpu"
        with torch.autocast(device_type=device_type, enabled=False):
            freqs = (inv_freq_expanded * position_ids_expanded).transpose(2, 3)
            if hasattr(self, "apply_interleaved_mrope"):  # transformers 4.57
                freqs = self.apply_interleaved_mrope(freqs, self.mrope_section)
                emb = torch.cat((freqs, freqs), dim=-1)
            else:  # transformers 5: the same interleaving (T, then H / W every 3rd frequency), followed by the cat
                emb = self.recomposition_frequencies(freqs)
            cos = emb.cos() * self.attention_scaling
            sin = emb.sin() * self.attention_scaling

        return cos.to(dtype=x.dtype), sin.to(dtype=x.dtype)

    patched_forward._comt_broadcast_patch = True
    Qwen3VLTextRotaryEmbedding.forward = patched_forward
    return True


def _is_cublas_invalid_value_error(error: Exception) -> bool:
    return "CUBLAS_STATUS_INVALID_VALUE" in str(error)


def _qwen_fp32_linear(layer: torch.nn.Module, inputs: torch.Tensor) -> torch.Tensor:
    bias = layer.bias.float() if getattr(layer, "bias", None) is not None else None
    device_type = inputs.device.type if isinstance(inputs.device.type, str) and inputs.device.type != "mps" else "cpu"
    with torch.autocast(device_type=device_type, enabled=False):
        return torch.nn.functional.linear(inputs.float(), layer.weight.float(), bias)


def _qwen_chunked_safe_attention(
    module: torch.nn.Module,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: Optional[torch.Tensor],
    *,
    dropout: float,
    scaling: Optional[float],
) -> tuple[torch.Tensor, None]:
    from transformers.integrations.sdpa_attention import repeat_kv

    key_states = repeat_kv(key, module.num_key_value_groups).contiguous()
    value_states = repeat_kv(value, module.num_key_value_groups).contiguous()

    batch_size, _, query_len, _ = query.shape
    key_len = key_states.shape[-2]
    query_chunk_size = 16 if query_len > 16 else query_len
    mask = attention_mask
    if isinstance(mask, torch.Tensor):
        if mask.ndim == 2:
            mask = mask[:, None, None, :]
        elif mask.ndim == 3:
            mask = mask[:, None, :, :]
        elif mask.ndim == 4:
            mask = mask[:, :, :query_len, :key_len]

    device_type = query.device.type if isinstance(query.device.type, str) and query.device.type != "mps" else "cpu"
    outputs = []
    with torch.autocast(device_type=device_type, enabled=False):
        query_states = query.float()
        key_states = key_states.float()
        value_states = value_states.float()
        scale = 1.0 if scaling is None else float(scaling)
        neg_inf = torch.finfo(torch.float32).min

        for start in range(0, query_len, query_chunk_size):
            end = min(start + query_chunk_size, query_len)
            query_chunk = query_states[:, :, start:end, :]
            scores = (query_chunk.unsqueeze(-2) * key_states.unsqueeze(-3)).sum(dim=-1)
            scores = scores * scale

            if mask is not None:
                mask_chunk = mask
                if mask_chunk.ndim == 4:
                    mask_chunk = mask_chunk[:, :, start:end, :key_len]
                if mask_chunk.dtype == torch.bool:
                    scores = scores.masked_fill(~mask_chunk, neg_inf)
                else:
                    scores = scores + mask_chunk.to(dtype=scores.dtype)
            elif getattr(module, "is_causal", False) and key_len > 1:
                q_positions = torch.arange(start, end, device=scores.device)
                k_positions = torch.arange(key_len, device=scores.device)
                causal_mask = k_positions.unsqueeze(0) > q_positions.unsqueeze(1)
                scores = scores.masked_fill(causal_mask.view(1, 1, end - start, key_len), neg_inf)

            attn_weights = torch.softmax(scores, dim=-1, dtype=torch.float32)
            if dropout > 0.0 and module.training:
                attn_weights = torch.nn.functional.dropout(attn_weights, p=dropout, training=True)
            attn_chunk = (attn_weights.unsqueeze(-1) * value_states.unsqueeze(-3)).sum(dim=-2)
            outputs.append(attn_chunk.to(dtype=query.dtype))

    attn_output = torch.cat(outputs, dim=2).transpose(1, 2).contiguous()
    return attn_output, None


def _patch_single_qwen_text_attention(module_path: str, class_name: str) -> bool:
    try:
        modeling_module = import_module(module_path)
        attention_cls = getattr(modeling_module, class_name)
        apply_rotary_pos_emb = getattr(modeling_module, "apply_rotary_pos_emb")
        eager_attention_forward = getattr(modeling_module, "eager_attention_forward")
        all_attention_functions = getattr(modeling_module, "ALL_ATTENTION_FUNCTIONS")
    except Exception:
        return False

    if getattr(attention_cls.forward, "_comt_chunked_fallback_patch", False):
        return False

    def patched_forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attention_mask: Optional[torch.Tensor],
        past_key_values: Optional[Any] = None,
        cache_position: Optional[torch.LongTensor] = None,
        **kwargs,
    ) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
        input_shape = hidden_states.shape[:-1]
        hidden_shape = (*input_shape, -1, self.head_dim)
        output_dtype = hidden_states.dtype

        projection_fallback_used = False
        try:
            query_proj = self.q_proj(hidden_states)
            key_proj = self.k_proj(hidden_states)
            value_proj = self.v_proj(hidden_states)
        except RuntimeError as error:
            if not _is_cublas_invalid_value_error(error):
                raise

            if not getattr(self, "_comt_projection_fallback_logged", False):
                logger.warning_rank0(
                    f"Falling back to fp32 Qwen text projections on layer {self.layer_idx} after "
                    "CUBLAS_STATUS_INVALID_VALUE in q/k/v projection GEMM."
                )
                self._comt_projection_fallback_logged = True

            projection_fallback_used = True
            query_proj = _qwen_fp32_linear(self.q_proj, hidden_states)
            key_proj = _qwen_fp32_linear(self.k_proj, hidden_states)
            value_proj = _qwen_fp32_linear(self.v_proj, hidden_states)

        query_states = self.q_norm(query_proj.view(hidden_shape)).transpose(1, 2)
        key_states = self.k_norm(key_proj.view(hidden_shape)).transpose(1, 2)
        value_states = value_proj.view(hidden_shape).transpose(1, 2)

        cos, sin = position_embeddings
        query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin)

        if past_key_values is not None:
            cache_kwargs = {"sin": sin, "cos": cos, "cache_position": cache_position}
            key_states, value_states = past_key_values.update(key_states, value_states, self.layer_idx, cache_kwargs)

        attention_interface = eager_attention_forward
        if self.config._attn_implementation != "eager":
            attention_interface = all_attention_functions[self.config._attn_implementation]

        dropout = 0.0 if not self.training else self.attention_dropout
        try:
            attn_output, attn_weights = attention_interface(
                self,
                query_states,
                key_states,
                value_states,
                attention_mask,
                dropout=dropout,
                scaling=self.scaling,
                **kwargs,
            )
        except RuntimeError as error:
            if not _is_cublas_invalid_value_error(error):
                raise

            if not getattr(self, "_comt_chunked_attention_fallback_logged", False):
                logger.warning_rank0(
                    f"Falling back to chunked Qwen text attention on layer {self.layer_idx} after "
                    "CUBLAS_STATUS_INVALID_VALUE in the default attention kernel."
                )
                self._comt_chunked_attention_fallback_logged = True

            attn_output, attn_weights = _qwen_chunked_safe_attention(
                self,
                query_states,
                key_states,
                value_states,
                attention_mask,
                dropout=dropout,
                scaling=self.scaling,
            )

        attn_output = attn_output.reshape(*input_shape, -1).contiguous()
        try:
            attn_output = self.o_proj(attn_output)
        except RuntimeError as error:
            if not _is_cublas_invalid_value_error(error):
                raise

            if not getattr(self, "_comt_output_projection_fallback_logged", False):
                logger.warning_rank0(
                    f"Falling back to fp32 Qwen output projection on layer {self.layer_idx} after "
                    "CUBLAS_STATUS_INVALID_VALUE in o_proj GEMM."
                )
                self._comt_output_projection_fallback_logged = True

            projection_fallback_used = True
            attn_output = _qwen_fp32_linear(self.o_proj, attn_output)

        if projection_fallback_used and attn_output.dtype != output_dtype:
            attn_output = attn_output.to(output_dtype)
        return attn_output, attn_weights

    patched_forward._comt_chunked_fallback_patch = True
    attention_cls.forward = patched_forward
    return True


def _maybe_patch_qwen_text_attention_fallback() -> bool:
    patched_any = False
    patched_any = _patch_single_qwen_text_attention(
        "transformers.models.qwen3_vl.modeling_qwen3_vl", "Qwen3VLTextAttention"
    ) or patched_any
    patched_any = _patch_single_qwen_text_attention(
        "transformers.models.qwen3_vl_moe.modeling_qwen3_vl_moe", "Qwen3VLMoeTextAttention"
    ) or patched_any
    return patched_any


def _patch_single_qwen_text_mlp(module_path: str, class_name: str) -> bool:
    try:
        modeling_module = import_module(module_path)
        mlp_cls = getattr(modeling_module, class_name)
    except Exception:
        return False

    if getattr(mlp_cls.forward, "_comt_fp32_fallback_patch", False):
        return False

    def patched_forward(self, x: torch.Tensor):
        try:
            return self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
        except RuntimeError as error:
            if not _is_cublas_invalid_value_error(error):
                raise

            if not getattr(self, "_comt_mlp_fallback_logged", False):
                logger.warning_rank0(
                    "Falling back to fp32 Qwen text MLP projections after CUBLAS_STATUS_INVALID_VALUE "
                    "in gate/up/down GEMM."
                )
                self._comt_mlp_fallback_logged = True

            output_dtype = x.dtype
            gate = _qwen_fp32_linear(self.gate_proj, x)
            up = _qwen_fp32_linear(self.up_proj, x)
            down = _qwen_fp32_linear(self.down_proj, self.act_fn(gate) * up)
            return down.to(output_dtype)

    patched_forward._comt_fp32_fallback_patch = True
    mlp_cls.forward = patched_forward
    return True


def _maybe_patch_qwen_text_mlp_fallback() -> bool:
    patched_any = False
    patched_any = _patch_single_qwen_text_mlp(
        "transformers.models.qwen3_vl.modeling_qwen3_vl", "Qwen3VLTextMLP"
    ) or patched_any
    patched_any = _patch_single_qwen_text_mlp(
        "transformers.models.qwen3_vl_moe.modeling_qwen3_vl_moe", "Qwen3VLMoeTextMLP"
    ) or patched_any
    return patched_any


def _maybe_patch_qwen2_5_vl_rope_index_mask() -> bool:
    """Let Qwen2.5-VL's get_rope_index accept the CoMT 4D additive bottleneck mask.

    Under DeepSpeed the trainer drops the collator's position_ids so the model recomputes mRoPE on-device; the bottleneck
    replaces the 2D attention_mask with a (B, 1, L, L) additive mask. transformers 4.57 Qwen3-VL reduces such a mask to its
    diagonal before calling get_rope_index (modeling_qwen3_vl.py ~1181); Qwen2.5-VL does not and fails with
    "IndexError: too many indices for tensor of dimension 1". This applies the same reduction for Qwen2.5-VL only.
    """
    try:
        from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import Qwen2_5_VLModel
    except Exception:
        return False
    if getattr(Qwen2_5_VLModel.get_rope_index, "_comt_mask4d_patch", False):
        return False
    original = Qwen2_5_VLModel.get_rope_index

    def patched(self, input_ids=None, image_grid_thw=None, video_grid_thw=None, second_per_grid_ts=None, attention_mask=None):
        if attention_mask is not None and getattr(attention_mask, "ndim", 0) == 4:
            attention_mask = torch.diagonal(attention_mask[:, 0], dim1=1, dim2=2)
            if attention_mask.dtype.is_floating_point:
                attention_mask = attention_mask / torch.finfo(attention_mask.dtype).min
                attention_mask = (1.0 - attention_mask).int()
        return original(self, input_ids, image_grid_thw, video_grid_thw, second_per_grid_ts, attention_mask)

    patched._comt_mask4d_patch = True
    Qwen2_5_VLModel.get_rope_index = patched
    return True

def _maybe_patch_qwen3_vl_rope_index_mask() -> bool:
    """[transformers 5] Let Qwen3-VL's get_rope_index accept the CoMT 4D additive bottleneck mask.

    transformers 4.57 reduced a (B, 1, L, L) attention mask to its diagonal inside Qwen3VLModel.forward before calling
    get_rope_index. transformers 5 passes the mask through unchanged and get_rope_index indexes
    `attention_mask[batch_idx].bool()`, which fails with "IndexError: too many indices for tensor of dimension 1" for
    the bottleneck mask. Same reduction as the Qwen2.5-VL patch above; applied only when the new signature
    (`mm_token_type_ids`) is present, i.e. on transformers >= 5.
    """
    try:
        from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLModel
    except Exception:
        return False
    original = Qwen3VLModel.get_rope_index
    if getattr(original, "_comt_mask4d_patch", False):
        return False
    if "mm_token_type_ids" not in inspect.signature(original).parameters:
        return False  # transformers 4.x reduces the mask itself

    def patched(self, input_ids, mm_token_type_ids, image_grid_thw=None, video_grid_thw=None, attention_mask=None, **kwargs):
        if attention_mask is not None and getattr(attention_mask, "ndim", 0) == 4:
            attention_mask = torch.diagonal(attention_mask[:, 0], dim1=1, dim2=2)
            if attention_mask.dtype.is_floating_point:
                attention_mask = attention_mask / torch.finfo(attention_mask.dtype).min
                attention_mask = (1.0 - attention_mask).int()
        return original(self, input_ids, mm_token_type_ids, image_grid_thw, video_grid_thw, attention_mask, **kwargs)

    patched._comt_mask4d_patch = True
    Qwen3VLModel.get_rope_index = patched
    return True


def _maybe_patch_deepspeed_bf16_overflow_skip() -> bool:
    """Skip optimizer steps whose gradients are inf/NaN under DeepSpeed ZeRO-1/2 in bf16.

    DeepSpeed (0.16.9, stage_1_and_2.py step()) runs check_overflow() only when `self.dtype == torch.float16`; in bf16 a
    single non-finite gradient is applied and every weight is NaN from then on. This wrapper runs the same inf/NaN check
    for bf16 so DeepSpeed takes its skip path ("OVERFLOW! ... Skipping step",
    gradients cleared, no update) and logs "[bf16-guard] ..." with a running count. Finite steps are unchanged.
    """
    try:
        from deepspeed.runtime.zero.stage_1_and_2 import DeepSpeedZeroOptimizer
    except Exception:
        return False
    if getattr(DeepSpeedZeroOptimizer, "_comt_bf16_guard", False):
        return True
    _orig_step = DeepSpeedZeroOptimizer.step

    def step(self, closure=None):
        if self.dtype == torch.bfloat16:
            self.check_overflow()
            if self.overflow:
                self._comt_bf16_skips = getattr(self, "_comt_bf16_skips", 0) + 1
                try:
                    import torch.distributed as dist
                    rank = dist.get_rank() if dist.is_initialized() else 0
                except Exception:
                    rank = 0
                if rank == 0:
                    logger.warning(
                        f"[bf16-guard] non-finite gradients -> optimizer step skipped (skips so far: {self._comt_bf16_skips})"
                    )
        return _orig_step(self, closure)

    DeepSpeedZeroOptimizer.step = step
    DeepSpeedZeroOptimizer._comt_bf16_guard = True
    return True


class CoMTTrainer(Seq2SeqTrainer):

    def __init__(
        self,
        anchor_supervisor,
        finetuning_args: "FinetuningArguments",
        processor: Optional["ProcessorMixin"],
        model_args: Optional["ModelArguments"] = None,
        gen_kwargs: Optional[dict[str, Any]] = None,
        **kwargs,
    ) -> None:
        # Configure FP8 environment if enabled
        if model_args is not None and model_args.fp8:
            configure_fp8_environment(model_args)
        if is_transformers_version_greater_than("4.46"):
            kwargs["processing_class"] = kwargs.pop("tokenizer")
        else:
            self.processing_class: PreTrainedTokenizer = kwargs.get("tokenizer")

        super().__init__(**kwargs)
        is_lora_finetuning = getattr(finetuning_args, "finetuning_type", None) == "lora"
        if not is_lora_finetuning:
            if _maybe_patch_qwen3_vl_rotary_embedding():
                logger.info_rank0(
                    "Patched Qwen3-VL rotary embedding to use broadcasted frequency construction instead of batched GEMM."
                )
            if _maybe_patch_qwen_text_attention_fallback():
                logger.info_rank0(
                    "Patched Qwen text attention to retry failed CUDA attention kernels with a chunked fallback."
                )
            if _maybe_patch_qwen_text_mlp_fallback():
                logger.info_rank0(
                    "Patched Qwen text MLP to retry failed CUDA projection GEMMs with an fp32 fallback."
                )
            if _maybe_patch_qwen2_5_vl_rope_index_mask():
                logger.info_rank0(
                    "Patched Qwen2.5-VL get_rope_index to reduce a 4D (bottleneck) attention mask to its diagonal, as Qwen3-VL does."
                )
            if _maybe_patch_qwen3_vl_rope_index_mask():
                logger.info_rank0(
                    "Patched Qwen3-VL get_rope_index (transformers >= 5) to reduce a 4D (bottleneck) attention mask to its diagonal."
                )
        if _maybe_patch_deepspeed_bf16_overflow_skip():
            logger.info_rank0(
                "Patched DeepSpeed ZeRO-1/2 step() to skip optimizer steps with inf/NaN gradients in bf16 (DeepSpeed only checks fp16)."
            )
        if processor is not None:
            # avoid wrong loss under gradient accumulation
            # https://github.com/huggingface/transformers/pull/36044#issuecomment-2746657112
            self.model_accepts_loss_kwargs = False

        self.finetuning_args = finetuning_args
        if gen_kwargs is not None:
            # https://github.com/huggingface/transformers/blob/v4.45.0/src/transformers/trainer_seq2seq.py#L287
            self._gen_kwargs = gen_kwargs

        if processor is not None:
            self.add_callback(SaveProcessorCallback(processor))

        if finetuning_args.use_badam:
            from badam import BAdamCallback, clip_grad_norm_old_version  # type: ignore

            self.accelerator.clip_grad_norm_ = MethodType(clip_grad_norm_old_version, self.accelerator)
            self.add_callback(BAdamCallback)

        if finetuning_args.use_dft_loss:
            from llamafactory.train.trainer_utils import dft_loss_func

            self.compute_loss_func = dft_loss_func

        # Verify FP8 status after trainer initialization (accelerator should be available)
        if model_args is not None and model_args.fp8 and hasattr(self, "accelerator"):
            verify_fp8_status(self.accelerator, model_args)
            
        
        self.model_args = model_args
        self._last_wandb_step = -1
        self._anchor_special_token_ids = None
        self._qwen_vl_recompute_position_ids_logged = False
        self.anchor_supervisor = anchor_supervisor
        if self.anchor_supervisor is not None:
            if getattr(self.finetuning_args, "finetuning_type", None) == "lora":
                self._set_anchor_backbones_device(self.accelerator.device)
                self.anchor_supervisor.to(self.accelerator.device)
                if getattr(self.accelerator, "num_processes", 1) > 1:
                    device_type = getattr(self.accelerator.device, "type", "cpu")
                    local_process_index = int(getattr(self.accelerator, "local_process_index", 0))
                    if device_type in {"cuda", "xpu", "npu", "mlu", "musa", "hpu"}:
                        device_ids = [local_process_index]
                        output_device = local_process_index
                    else:
                        device_ids = None
                        output_device = None
                    self.anchor_supervisor = torch.nn.parallel.DistributedDataParallel(
                        self.anchor_supervisor,
                        device_ids=device_ids,
                        output_device=output_device,
                        find_unused_parameters=True,
                    )
                    logger.info_rank0(
                        "Wrapped CoMT anchor supervisor in standalone DDP with "
                        "`find_unused_parameters=True` for LoRA training."
                    )
            else:
                # Register CoMT anchor heads as part of the main model so DDP/DeepSpeed can
                # manage their parameters together with the language model. Preparing the
                # anchor module separately triggers a second DeepSpeed init, which breaks
                # ZeRO-2 because no optimizer is supplied for that standalone module.
                if getattr(self.model, "anchor_supervisor", None) is not self.anchor_supervisor:
                    setattr(self.model, "anchor_supervisor", self.anchor_supervisor)
                self.anchor_supervisor = getattr(self.model, "anchor_supervisor")
                self._set_anchor_backbones_device(self.accelerator.device)

        if getattr(finetuning_args, "finetuning_type", None) == "lora":
            self._retie_word_embeddings()
            self._fix_new_token_embedding_collisions()

    def _fix_new_token_embedding_collisions(self) -> None:
        """Re-initialize any newly-added token embeddings that are bit-for-bit equal to
        image_token_id's embedding in bfloat16.

        Qwen3-VL's embedding table is over-provisioned (151936 rows vs 151669 actual tokens).
        The phantom rows contain arbitrary values; some happen to equal <|image_pad|>'s
        embedding in bfloat16.  An added token that lands on such a row would be matched as an
        image token by get_placeholder_mask() whenever a forward is given inputs_embeds without
        input_ids, causing a 'tokens != features' crash.
        """
        try:
            config = getattr(self.model, "config", None)
            image_token_id = getattr(config, "image_token_id", None)
            if image_token_id is None:
                return

            # processing_class may be a Processor (Qwen3VLProcessor) rather than a bare tokenizer
            proc = getattr(self, "processing_class", None)
            if proc is None:
                return
            tokenizer = proc.tokenizer if hasattr(proc, "tokenizer") else proc
            if not hasattr(tokenizer, "convert_tokens_to_ids"):
                return

            add_tokens_val = getattr(self.model_args, "add_tokens", None) if self.model_args is not None else None
            if not add_tokens_val:
                return
            # model_args.add_tokens is already a list after ModelArguments.__post_init__
            if isinstance(add_tokens_val, list):
                new_tokens = [t.strip() for t in add_tokens_val if t.strip()]
            else:
                new_tokens = [t.strip() for t in add_tokens_val.split(",") if t.strip()]

            new_token_ids = []
            for tok in new_tokens:
                tid = tokenizer.convert_tokens_to_ids(tok)
                if tid is not None and tid != getattr(tokenizer, "unk_token_id", None):
                    new_token_ids.append(tid)

            if not new_token_ids:
                return

            embed = self.model.get_input_embeddings()
            embed_weight = embed.weight.data  # shape [vocab, hidden]

            # Compute safe init: mean of the base Qwen vocab (non-phantom rows)
            base_vocab_end = min(image_token_id + 1, min(new_token_ids))
            if base_vocab_end <= 0:
                return
            safe_init = embed_weight[:base_vocab_end].float().mean(dim=0).to(embed_weight.dtype)

            image_emb_bf16 = embed_weight[image_token_id].bfloat16()
            fixed = []
            for tid in new_token_ids:
                if tid >= embed_weight.shape[0]:
                    continue
                if torch.all(embed_weight[tid].bfloat16() == image_emb_bf16).item():
                    embed_weight[tid] = safe_init
                    fixed.append(tid)

            if fixed:
                logger.warning_rank0(
                    f"Re-initialized {len(fixed)} new-token embedding(s) that collided with "
                    f"image_pad (id={image_token_id}) in bfloat16: {fixed[:8]}{'...' if len(fixed) > 8 else ''}. "
                    f"Root cause: Qwen3-VL phantom over-provisioned rows in embed_tokens."
                )
            else:
                logger.info_rank0("_fix_new_token_embedding_collisions: no collisions found.")
        except Exception as e:
            logger.warning_rank0(f"_fix_new_token_embedding_collisions failed (non-fatal): {e}")

    def _retie_word_embeddings(self) -> None:
        try:
            embed = self.model.get_input_embeddings()
            lm_head = self.model.get_output_embeddings()
            if embed is None or lm_head is None:
                return
            if not hasattr(embed, "modules_to_save"):
                return

            raw = self.model
            while hasattr(raw, "base_model"):
                next_raw = raw.base_model
                if next_raw is raw:
                    break
                raw = next_raw

            config = getattr(raw, "config", None) or getattr(self.model, "config", None)
            if config is not None and not getattr(config, "tie_word_embeddings", True):
                return

            active_adapter = getattr(embed, "active_adapter", None)
            if active_adapter is None:
                return

            modules_to_save = embed.modules_to_save
            if active_adapter not in modules_to_save:
                return

            active_embed = modules_to_save[active_adapter]
            if active_embed is None:
                return

            lm_head._parameters["weight"] = active_embed.weight
            logger.info_rank0(
                "Re-tied lm_head.weight to active embed_tokens module weight after PEFT modules_to_save wrapping."
            )
        except Exception as e:
            logger.warning_rank0(f"Failed to re-tie embed_tokens and lm_head: {e}")

    def _unwrap_anchor_supervisor(self):
        anchor_model = self.anchor_supervisor
        if anchor_model is None:
            return None
        if hasattr(self, "accelerator") and self.accelerator is not None:
            try:
                anchor_model = self.accelerator.unwrap_model(anchor_model)
            except Exception:
                pass
        if hasattr(anchor_model, "module"):
            anchor_model = anchor_model.module
        return anchor_model

    def _resolve_pointer_token_id(self) -> Optional[int]:
        cached = getattr(self, "_pointer_token_id_cache", "unset")
        if cached != "unset":
            return cached
        tok = getattr(self, "processing_class", None)
        tok = getattr(tok, "tokenizer", tok)
        token = str(getattr(self.finetuning_args, "pointer_token", "<point>"))
        tid = None
        if tok is not None:
            resolved = tok.convert_tokens_to_ids(token)
            unk = getattr(tok, "unk_token_id", None)
            if resolved is not None and resolved >= 0 and resolved != unk:
                tid = int(resolved)
        self._pointer_token_id_cache = tid
        return tid

    @staticmethod
    def _summarize_tensor_for_log(name: str, value: Any) -> str:
        if value is None:
            return f"{name}=None"
        if not isinstance(value, torch.Tensor):
            return f"{name}=<{type(value).__name__}>"

        summary = (
            f"{name}: shape={tuple(value.shape)}, dtype={value.dtype}, device={value.device}, "
            f"stride={tuple(value.stride())}, contiguous={value.is_contiguous()}"
        )
        if value.numel() == 0:
            return summary + ", empty"

        detached = value.detach()
        try:
            if detached.dtype == torch.bool:
                true_count = int(detached.sum().item())
                return summary + f", true={true_count}"

            if detached.dtype.is_floating_point:
                stats_tensor = detached.float()
                min_val = float(stats_tensor.min().item())
                max_val = float(stats_tensor.max().item())
            else:
                min_val = int(detached.min().item())
                max_val = int(detached.max().item())
            return summary + f", min={min_val}, max={max_val}"
        except Exception:
            return summary

    def _log_model_forward_failure(
        self,
        raw_model: torch.nn.Module,
        model_inputs: dict[str, Any],
        error: Exception,
        extra_tensors: Optional[dict[str, Any]] = None,
    ) -> None:
        try:
            local_rank = int(os.getenv("LOCAL_RANK", "0"))
            global_rank = int(os.getenv("RANK", str(local_rank)))
            world_size = int(os.getenv("WORLD_SIZE", "1"))
            log_lines = [
                "Model forward failed. Batch diagnostics:",
                f"rank={global_rank}, local_rank={local_rank}, world_size={world_size}",
                f"error={error.__class__.__name__}: {error}",
                f"keys={sorted(model_inputs.keys())}",
                self._summarize_tensor_for_log("input_ids", model_inputs.get("input_ids")),
                self._summarize_tensor_for_log("attention_mask", model_inputs.get("attention_mask")),
                self._summarize_tensor_for_log("labels", model_inputs.get("labels")),
                self._summarize_tensor_for_log("position_ids", model_inputs.get("position_ids")),
                self._summarize_tensor_for_log("rope_deltas", model_inputs.get("rope_deltas")),
                self._summarize_tensor_for_log("image_grid_thw", model_inputs.get("image_grid_thw")),
                self._summarize_tensor_for_log("video_grid_thw", model_inputs.get("video_grid_thw")),
                self._summarize_tensor_for_log("pixel_values", model_inputs.get("pixel_values")),
                self._summarize_tensor_for_log("pixel_values_videos", model_inputs.get("pixel_values_videos")),
            ]
            if extra_tensors:
                for name, value in extra_tensors.items():
                    log_lines.append(self._summarize_tensor_for_log(name, value))

            config = getattr(raw_model, "config", None)
            image_token_id = getattr(config, "image_token_id", None)
            video_token_id = getattr(config, "video_token_id", None)
            vision_start_token_id = getattr(config, "vision_start_token_id", None)
            spatial_merge_size = getattr(getattr(config, "vision_config", None), "spatial_merge_size", None)

            input_ids = model_inputs.get("input_ids")
            attention_mask = model_inputs.get("attention_mask")
            image_grid_thw = model_inputs.get("image_grid_thw")
            if isinstance(input_ids, torch.Tensor) and input_ids.ndim == 2:
                valid_tokens = input_ids[0]
                if isinstance(attention_mask, torch.Tensor) and attention_mask.ndim == 2:
                    valid_tokens = valid_tokens[attention_mask[0] > 0]

                token_counts = []
                if vision_start_token_id is not None:
                    token_counts.append(f"vision_start={int((valid_tokens == vision_start_token_id).sum().item())}")
                if image_token_id is not None:
                    token_counts.append(f"image={int((valid_tokens == image_token_id).sum().item())}")
                if video_token_id is not None:
                    token_counts.append(f"video={int((valid_tokens == video_token_id).sum().item())}")
                if token_counts:
                    log_lines.append("sample0_special_tokens: " + ", ".join(token_counts))

                if (
                    isinstance(image_grid_thw, torch.Tensor)
                    and image_grid_thw.numel() > 0
                    and spatial_merge_size is not None
                ):
                    expected_image_tokens = int(
                        (image_grid_thw.detach().cpu().prod(dim=1) // int(spatial_merge_size) ** 2).sum().item()
                    )
                    log_lines.append(f"sample0_expected_image_tokens={expected_image_tokens}")

            failure_dump: dict[str, Any] = {
                "error_type": error.__class__.__name__,
                "error_message": str(error),
                "model_type": getattr(config, "model_type", None),
            }
            for source_name, source in (("model_inputs", model_inputs), ("extra_tensors", extra_tensors or {})):
                serialized: dict[str, Any] = {}
                for name, value in source.items():
                    if isinstance(value, torch.Tensor):
                        serialized[name] = value.detach().cpu().clone()
                    elif isinstance(value, (str, int, float, bool)) or value is None:
                        serialized[name] = value
                    elif isinstance(value, (list, tuple)):
                        serialized[name] = list(value)
                    else:
                        serialized[name] = repr(value)
                failure_dump[source_name] = serialized
            failure_dump_path = "/tmp/llamafactory_comt_forward_failure.pt"
            torch.save(failure_dump, failure_dump_path)
            log_lines.append(f"failure_dump_path={failure_dump_path}")

            logger.error("\n".join(log_lines))
        except Exception as log_error:
            logger.error(f"Failed to log model forward diagnostics: {log_error}")

    @staticmethod
    def _make_tensor_contiguous(value: Any, *, force_clone: bool = False) -> Any:
        if not isinstance(value, torch.Tensor):
            return value
        if force_clone:
            return value.clone().contiguous()
        return value.contiguous() if not value.is_contiguous() else value

    def _normalize_qwen_vl_inputs(self, model_inputs: dict[str, Any]) -> dict[str, Any]:
        normalized = dict(model_inputs)
        clone_keys = {"position_ids", "rope_deltas"}
        contiguous_keys = {
            "input_ids",
            "attention_mask",
            "labels",
            "inputs_embeds",
            "image_grid_thw",
            "video_grid_thw",
            "pixel_values",
            "pixel_values_videos",
        }
        for key in clone_keys:
            if key in normalized:
                normalized[key] = self._make_tensor_contiguous(normalized[key], force_clone=True)
        for key in contiguous_keys:
            if key in normalized:
                normalized[key] = self._make_tensor_contiguous(normalized[key])
        return normalized

    def _set_anchor_backbones_device(self, device: "torch.device") -> None:
        if self.anchor_supervisor is None:
            return

        seen_backbones = set()
        for branch_name in ("sam_branch",):
            branch = getattr(self.anchor_supervisor, branch_name, None)
            backbones = getattr(branch, "backbones", None)
            if backbones is None:
                continue
            if id(backbones) in seen_backbones:
                continue
            seen_backbones.add(id(backbones))
            set_device = getattr(backbones, "set_device", None)
            if callable(set_device):
                set_device(device)

    def _resolve_special_token_id(self, token: str) -> Optional[int]:
        tokenizer = getattr(self, "processing_class", None)
        if tokenizer is None:
            return None

        convert_tokens_to_ids = getattr(tokenizer, "convert_tokens_to_ids", None)
        if not callable(convert_tokens_to_ids):
            return None

        token_id = convert_tokens_to_ids(token)
        if token_id is None:
            return None

        unk_token_id = getattr(tokenizer, "unk_token_id", None)
        if unk_token_id is not None and token_id == unk_token_id:
            convert_ids_to_tokens = getattr(tokenizer, "convert_ids_to_tokens", None)
            if callable(convert_ids_to_tokens) and convert_ids_to_tokens(token_id) != token:
                return None

        return int(token_id)

    def _get_anchor_special_token_ids(self) -> dict[str, Optional[int]]:
        cached_ids = getattr(self, "_anchor_special_token_ids", None)
        if cached_ids is not None:
            return cached_ids

        cached_ids = {
            "sam_start": self._resolve_special_token_id(SAM_START_TOKEN),
            "sam_end": self._resolve_special_token_id(SAM_END_TOKEN),
            "sam_empty": self._resolve_special_token_id(SAM_EMPTY_TOKEN),
            "sam_pad": self._resolve_special_token_id(SAM_PAD_TOKEN),
            "depth_start": self._resolve_special_token_id(DEPTH_START_TOKEN),
            "depth_end": self._resolve_special_token_id(DEPTH_END_TOKEN),
            "depth_pad": self._resolve_special_token_id(DEPTH_PAD_TOKEN),
            "dino_start": self._resolve_special_token_id(DINO_START_TOKEN),
            "dino_end": self._resolve_special_token_id(DINO_END_TOKEN),
            "dino_pad": self._resolve_special_token_id(DINO_PAD_TOKEN),
            # global-gist spans (carriers, not text-to-predict — pad interiors CE-masked).
            "gdino_start": self._resolve_special_token_id("<|gdino_start|>"),
            "gdino_end": self._resolve_special_token_id("<|gdino_end|>"),
            "gdino_pad": self._resolve_special_token_id("<|gdino_pad|>"),
            "gdepth_start": self._resolve_special_token_id("<|gdepth_start|>"),
            "gdepth_end": self._resolve_special_token_id("<|gdepth_end|>"),
            "gdepth_pad": self._resolve_special_token_id("<|gdepth_pad|>"),
        }
        # g16: every gdino pad id (single <|gdino_pad|> and/or distinct <|gdino_pad_1..N|>) for CE masking.
        cached_ids["gdino_pads"] = tuple(i for i in [cached_ids.get("gdino_pad")]
                                         + [self._resolve_special_token_id(f"<|gdino_pad_{k}|>") for k in range(1, 65)] if i is not None)
        self._anchor_special_token_ids = cached_ids
        return cached_ids

    def _bottleneck_token_ids(self):
        cached = getattr(self, "_bneck_ids", None)
        if cached is not None:
            return cached
        raw = self.model.module if hasattr(self.model, "module") else self.model
        cfg = getattr(raw, "config", None)
        img = getattr(cfg, "image_token_id", None) if cfg is not None else None
        anc = self._get_anchor_special_token_ids()
        glimpse = [anc[k] for k in ("sam_pad", "dino_pad", "depth_pad") if anc.get(k) is not None]
        gist = [self._resolve_special_token_id(g.strip())
                for g in str(getattr(self.finetuning_args, "bottleneck_gist_tokens", "")).split(",") if g.strip()]
        gist = [g for g in gist if g is not None]
        cached = {"image": img, "gist": gist, "glimpse": glimpse}
        self._bneck_ids = cached
        return cached

    def _build_bottleneck_mask(self, input_ids, dtype=torch.float32):
        """v50 HARD attention-topology bottleneck: 4D additive mask [B,1,T,T].
        Causal, PLUS reasoning/answer TEXT tokens cannot attend to raw IMAGE tokens — only image/gist/
        glimpse queries may read image keys. 0 = allowed, min = blocked. Returns None if no image tokens."""
        ids = self._bottleneck_token_ids()
        if ids["image"] is None:
            return None
        B, T = input_ids.shape
        dev = input_ids.device
        is_img = (input_ids == ids["image"])                                 # [B,T] key is image
        # COMT_BN_IMG_KEEP_EVERY=N (N>=2): leave every N-th image token readable by TEXT, so the text
        # keeps a coarse spatial view of the picture while fine detail still has to arrive through the
        # grounding tokens. Measured motivation: under the full block the only depth path to the text is
        # the 4 <|gdepth_pad|> tokens, a ~340x compression of the 1369 patch tokens, and 3D-Depth tracks
        # cumulative exposure at r=-0.885. 0/unset = block every image token (original v50 behaviour).
        _keep_every = int(os.environ.get("COMT_BN_IMG_KEEP_EVERY", "0") or 0)
        if _keep_every >= 2:
            _img_rank = is_img.cumsum(dim=1) - 1                              # index of each image token
            is_blocked = is_img & ((_img_rank % _keep_every) != 0)
        else:
            is_blocked = is_img
        can_read = is_img.clone()                                            # queries allowed to read image
        for tid in ids["gist"] + ids["glimpse"]:
            can_read |= (input_ids == tid)
        causal = torch.tril(torch.ones(T, T, device=dev, dtype=torch.bool))  # [T,T] key j <= query i
        # block[b,i,j] = BLOCKED image key j AND query i may not read image
        allow = causal.unsqueeze(0) & ~(is_blocked.unsqueeze(1) & (~can_read).unsqueeze(2))  # [B,T,T]
        # 50%-sample gating — a random Bernoulli(prob) subset gets the bottleneck; the rest get
        # PLAIN causal (full image attention) so the model also learns to answer normally. prob=1.0 => v50.
        prob = float(getattr(self.finetuning_args, "bottleneck_prob", 1.0) or 1.0)
        # v73-sched: env-gated TRAPEZOID curriculum for the bottleneck rate — ramp low->peak over the
        # first `peakfrac` of training, then peak->end over the rest. COMT_BOTTLENECK_SCHEDULE=trapezoid.
        if os.environ.get("COMT_BOTTLENECK_SCHEDULE") == "trapezoid":
            _gs = float(getattr(self.state, "global_step", 0) or 0)
            _ms = float(getattr(self.state, "max_steps", 0) or 0)
            if _ms > 0:
                # COMT_BN_WARMUP_STEPS: hold the bottleneck OFF for the first N optimizer steps, then
                # run the trapezoid over the REMAINING steps. Default 0 reproduces the old curve
                # exactly (_pp collapses to _gs/_ms), so existing runs are unaffected.
                _ws = float(os.environ.get("COMT_BN_WARMUP_STEPS", "0") or 0)
                _p0 = float(os.environ.get("COMT_BN_START", "0.3"))
                _pk = float(os.environ.get("COMT_BN_PEAK", "1.0"))
                _pe = float(os.environ.get("COMT_BN_END", "0.5"))
                _pf = float(os.environ.get("COMT_BN_PEAKFRAC", "0.5"))
                if _gs < _ws:
                    _pp, prob = 0.0, 0.0
                else:
                    _pp = min(1.0, (_gs - _ws) / max(1e-6, _ms - _ws))
                    prob = (_p0 + (_pk - _p0) * (_pp / max(1e-6, _pf))) if _pp <= _pf \
                           else (_pk + (_pe - _pk) * ((_pp - _pf) / max(1e-6, 1.0 - _pf)))
                _le = int(os.environ.get("COMT_BN_LOG_EVERY", "50") or 50)
                if int(_gs) % max(1, _le) == 0 and self.is_world_process_zero():
                    logger.info_rank0(f"[bn-sched] step {int(_gs)}/{int(_ms)} warmup={int(_ws)} progress={_pp:.3f} bottleneck_prob={prob:.3f}")
        if prob < 1.0:
            sel = torch.rand(B, device=dev) < prob                            # [B] which samples bottlenecked
            allow = torch.where(sel.view(B, 1, 1), allow, causal.unsqueeze(0).expand(B, T, T))
        add = torch.zeros(B, 1, T, T, device=dev, dtype=dtype)
        add.masked_fill_(~allow.unsqueeze(1), torch.finfo(dtype).min)
        return add

    @staticmethod
    def _mask_nonempty_anchor_span_(
        seq_input_ids: torch.Tensor,
        seq_labels: torch.Tensor,
        *,
        start_id: int,
        end_id: int,
        pad_id: int,
        extra_end_ids: tuple = (),
    ) -> None:
        """`extra_end_ids` exists for <|sam_empty|>. A span it closes carries no <|sam_end|> at all,
        so pairing on <|sam_end|> alone returns early and leaves that sample's pads CE-trained while
        every other sample has them masked; in a sequence mixing both kinds it also pairs a normal
        span's start with an end sitting past the empty span."""
        start_positions = torch.nonzero(seq_input_ids == start_id, as_tuple=False).flatten()
        end_mask = seq_input_ids == end_id
        for _eid in extra_end_ids:
            if _eid is not None:
                end_mask = end_mask | (seq_input_ids == _eid)
        end_positions = torch.nonzero(end_mask, as_tuple=False).flatten()
        if start_positions.numel() == 0 or end_positions.numel() == 0:
            return

        end_idx = 0
        end_positions_list = end_positions.tolist()
        for start_pos in start_positions.tolist():
            while end_idx < len(end_positions_list) and end_positions_list[end_idx] < start_pos:
                end_idx += 1
            if end_idx >= len(end_positions_list):
                break

            end_pos = int(end_positions_list[end_idx])
            end_idx += 1
            span_input_ids = seq_input_ids[start_pos : end_pos + 1]
            _pad_hit = (torch.isin(span_input_ids, torch.as_tensor(list(pad_id), device=span_input_ids.device, dtype=span_input_ids.dtype))
                        if isinstance(pad_id, (tuple, list)) else (span_input_ids == pad_id))   # g16: pad-id set
            if not torch.any(_pad_hit):
                continue

            span_labels = seq_labels[start_pos : end_pos + 1]
            # Mask only <|sam_pad|> / <|depth_pad|> from CE loss (LISA-style).
            # These are the actual SAM/depth anchor tokens whose hidden states feed the
            # branch projector/decoder — the branch gradient owns their representation.
            # <|sam_start|> and <|sam_end|> are span delimiters and MUST retain CE so
            # the model learns when to open and close spans autoregressively.
            span_special_mask = _pad_hit
            span_trainable_mask = span_labels != IGNORE_INDEX
            seq_labels[start_pos : end_pos + 1] = span_labels.masked_fill(
                span_special_mask & span_trainable_mask, IGNORE_INDEX
            )

    def _maybe_mask_anchor_ce_labels(
        self, input_ids: Optional[torch.Tensor], labels: Optional[torch.Tensor]
    ) -> Optional[torch.Tensor]:
        if labels is None or input_ids is None:
            return labels
        if not bool(getattr(self.finetuning_args, "train_on_empty_anchor_tokens_only", False)):
            return labels

        token_ids = self._get_anchor_special_token_ids()
        # g16m: the per-object <|depth_*|> span is retired (0 occurrences in the data; the tokens are no longer
        # added), so only the SAM span is required; the depth mask below runs only when its tokens exist.
        required_tokens = (
            ("sam_start", "sam_end", "sam_pad"),
        )
        missing = [
            token_name
            for token_group in required_tokens
            for token_name in token_group
            if token_ids[token_name] is None
        ]
        if missing:
            raise ValueError(
                "Missing CoMT special tokens required for `train_on_empty_anchor_tokens_only`: "
                + ", ".join(missing)
            )

        masked_labels = labels.clone()
        for sample_idx in range(masked_labels.size(0)):
            seq_input_ids = input_ids[sample_idx]
            seq_labels = masked_labels[sample_idx]
            self._mask_nonempty_anchor_span_(
                seq_input_ids,
                seq_labels,
                start_id=token_ids["sam_start"],
                end_id=token_ids["sam_end"],
                pad_id=token_ids["sam_pad"],
                extra_end_ids=(token_ids.get("sam_empty"),),
            )
            if token_ids.get("depth_start") is not None and token_ids.get("depth_end") is not None and token_ids.get("depth_pad") is not None:
                self._mask_nonempty_anchor_span_(
                    seq_input_ids,
                    seq_labels,
                    start_id=token_ids["depth_start"],
                    end_id=token_ids["depth_end"],
                    pad_id=token_ids["depth_pad"],
                )
            # v51 global-gist spans: mask the pad interiors (carriers, forced at inference),
            # keep <gdino_start>/<gdino_end> supervised so the emission TRIGGER stays trained.
            for _g in ("gdino", "gdepth"):
                if token_ids.get(f"{_g}_start") is not None and token_ids.get(f"{_g}_pad") is not None:
                    self._mask_nonempty_anchor_span_(
                        seq_input_ids,
                        seq_labels,
                        start_id=token_ids[f"{_g}_start"],
                        end_id=token_ids[f"{_g}_end"],
                        pad_id=(token_ids["gdino_pads"] if _g == "gdino" and token_ids.get("gdino_pads") else token_ids[f"{_g}_pad"]),
                    )
            # DINO spans (Approach A) are optional — only present when the tokenizer has the tokens.
            if token_ids.get("dino_start") is not None and token_ids.get("dino_pad") is not None:
                self._mask_nonempty_anchor_span_(
                    seq_input_ids,
                    seq_labels,
                    start_id=token_ids["dino_start"],
                    end_id=token_ids["dino_end"],
                    pad_id=token_ids["dino_pad"],
                )

        # <|visual_token|> carriers (an older data format; not in the released token set) sit
        # outside the [start..end] spans masked above. They are never text to predict.
        vt_id = self._resolve_special_token_id(VISUAL_TOKEN)
        if vt_id is not None:
            masked_labels[input_ids == vt_id] = IGNORE_INDEX

        # <point_end> closes the <point> feature carrier. It is force-injected after <point>
        # at inference, so we mask its label from CE (like the pads): this DROPS the next-token CE
        # on the <point> hidden (h_point predicts labels[<point_end> pos]) so h_point carries ONLY
        # the pointer-projection loss (no more objective clash / point-drift/loop). The <point>
        # OPENER keeps its emit-CE (model still learns WHEN to point); the high-entropy
        # text-resumption CE lives on <point_end>'s OWN next token, which stays supervised.
        # Inert for non-v71 configs: _resolve_special_token_id returns None when the token is absent.
        pend_id = self._resolve_special_token_id("<point_end>")
        if pend_id is not None:
            _pend_hits = int((input_ids == pend_id).sum().item())
            masked_labels[input_ids == pend_id] = IGNORE_INDEX
            # Verify the mask actually FIRES (a silently-matching-nothing mask is the classic failure
            # mode here): log the first batch that carries <point_end> and the running total.
            self._pend_masked_total = int(getattr(self, "_pend_masked_total", 0)) + _pend_hits
            if _pend_hits and not getattr(self, "_pend_mask_logged", False) and self.is_world_process_zero():
                logger.info_rank0(
                    f"[point_end fix] CE-masking <point_end> (id={pend_id}): {_pend_hits} label(s) masked in this "
                    f"batch -> h_point drops its next-token CE and carries only the pointer loss."
                )
                self._pend_mask_logged = True

        return masked_labels

    @override
    def training_step(self, model: torch.nn.Module, inputs: dict, *args, **kwargs) -> torch.Tensor:
        model.train()
        if self.anchor_supervisor is not None:
            self.anchor_supervisor.train()

        inputs = self._prepare_inputs(inputs)

        with self.compute_loss_context_manager():
            loss = self.compute_loss(model, inputs)

        # DeepSpeed ZeRO reduces gradients per parameter in backward-hook order and has no
        # find_unused_parameters. A head that receives a gradient on one rank but not on another (the depth heads only
        # on depth rows, the sam_empty null latent only on sam_empty rows, the pointer head only on pointer rows)
        # desynchronizes the reduce and the ranks hang at the first optimizer step (seen in practice: both ranks stuck in
        # get_grad_norm_direct). The LoRA path avoided it with a standalone DDP(find_unused_parameters=True). Touch every
        # trainable anchor parameter with a zero-weighted term so all ranks always reduce the same parameter set.
        if self.anchor_supervisor is not None and getattr(self, "is_deepspeed_enabled", False):
            _touch = [p for p in self.anchor_supervisor.parameters() if p.requires_grad]
            if _touch:
                loss = loss + sum(p.float().sum() for p in _touch) * 0.0

        if self.args.gradient_accumulation_steps > 1:
            loss = loss / self.args.gradient_accumulation_steps

        self.accelerator.backward(loss)

        # HuggingFace clips model.parameters() externally, but anchor_supervisor lives in a
        # separate param_group and is never included in that clip. Clip here after every
        # backward to keep the head gradients bounded.
        if self.anchor_supervisor is not None:
            max_norm = float(getattr(self.args, "max_grad_norm", 0.0) or 0.0)
            if max_norm > 0.0:
                torch.nn.utils.clip_grad_norm_(
                    self.anchor_supervisor.parameters(), max_norm
                )

        return loss.detach()

    
    @override
    def create_optimizer(self) -> "torch.optim.Optimizer":
        if self.optimizer is None:
            self.optimizer = create_custom_optimizer(self.model, self.args, self.finetuning_args)
        
        super().create_optimizer()
        anchor_params = list(self.anchor_supervisor.parameters()) if self.anchor_supervisor is not None else []
        if anchor_params:
            existing_param_ids = {id(p) for group in self.optimizer.param_groups for p in group["params"]}
            new_params = [p for p in anchor_params if id(p) not in existing_param_ids]
            if new_params:
                _alr = float(os.environ.get("COMT_ANCHOR_LR", self.args.learning_rate))   # heads may use their own lr
                self.optimizer.add_param_group({"params": new_params, "lr": _alr})
        return self.optimizer

    @override
    def create_scheduler(
        self, num_training_steps: int, optimizer: Optional["torch.optim.Optimizer"] = None
    ) -> "torch.optim.lr_scheduler.LRScheduler":
        if self.lr_scheduler is None:
            create_custom_scheduler(self.args, num_training_steps, optimizer)
        return super().create_scheduler(num_training_steps, optimizer)

    @override
    def _get_train_sampler(self, *args, **kwargs) -> Optional["torch.utils.data.Sampler"]:
        if self.finetuning_args.disable_shuffling:
            return torch.utils.data.SequentialSampler(self.train_dataset)

        return super()._get_train_sampler(*args, **kwargs)

    @override
    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        run_anchor_supervision = bool(
            self.anchor_supervisor is not None
            and self.finetuning_args.enable_anchor_tokens
            and (
                float(getattr(self.finetuning_args, "anchor_loss_weight", 0.0)) > 0.0
                or float(getattr(self.finetuning_args, "anchor_sam_weight", 1.0)) > 0.0
            )
        )

        model_inputs = dict(inputs)
        removed_position_ids = None
        removed_rope_deltas = None
        if "labels" in model_inputs:
            model_inputs["labels"] = self._maybe_mask_anchor_ce_labels(
                model_inputs.get("input_ids"), model_inputs.get("labels")
            )

        # Only override collator-provided mRoPE inputs when a distributed wrapper is active.
        # In single-GPU training, Qwen3-VL is more stable with the collator-generated
        # `position_ids`/`rope_deltas`; dropping them regressed the first forward pass.
        raw_model = model.module if hasattr(model, "module") else model
        model_config = getattr(raw_model, "config", None)
        model_type = getattr(model_config, "model_type", None)
        should_recompute_qwen_vl_position_ids = bool(
            getattr(self, "is_deepspeed_enabled", False) or getattr(self, "is_fsdp_enabled", False)
        )
        if model_type in {"qwen3_vl", "qwen3_vl_moe", "qwen2_5_vl"} and should_recompute_qwen_vl_position_ids:
            removed_position_ids = model_inputs.pop("position_ids", None)
            removed_rope_deltas = model_inputs.pop("rope_deltas", None)
            if (
                not self._qwen_vl_recompute_position_ids_logged
                and (removed_position_ids is not None or removed_rope_deltas is not None)
                and self.is_world_process_zero()
            ):
                logger.info_rank0(
                    "Dropping collator-provided `position_ids`/`rope_deltas` for Qwen3-VL because a "
                    "distributed wrapper is active and the model will recompute mRoPE indices on-device."
                )
                self._qwen_vl_recompute_position_ids_logged = True

        if model_type in {"qwen3_vl", "qwen3_vl_moe", "qwen2_5_vl"}:
            model_inputs = self._normalize_qwen_vl_inputs(model_inputs)

        # v50 HARD attention-topology bottleneck: replace the 2D mask with a 4D additive mask so
        # reasoning/answer TEXT cannot attend to raw image tokens (only gist + glimpse tokens read image).
        if bool(getattr(self.finetuning_args, "enable_bottleneck_mask", False)) and model_inputs.get("input_ids") is not None:
            _bm = self._build_bottleneck_mask(model_inputs["input_ids"], dtype=next(model.parameters()).dtype)  # SDPA needs the additive mask in the query dtype (DeepSpeed bf16 has no autocast to hide an fp32 mask)
            if _bm is not None:
                model_inputs["attention_mask"] = _bm
                if not getattr(self, "_bneck_logged", False):
                    _bid = self._bottleneck_token_ids()
                    logger.info_rank0(f"[bottleneck] HARD mask ON: image={_bid['image']} gist={_bid['gist']} glimpse={_bid['glimpse']}")
                    self._bneck_logged = True
        try:
            outputs = model(
                **model_inputs,
                output_hidden_states=run_anchor_supervision,
            )
        except Exception as error:
            self._log_model_forward_failure(
                raw_model,
                model_inputs,
                error,
                extra_tensors={
                    "removed_position_ids": removed_position_ids,
                    "removed_rope_deltas": removed_rope_deltas,
                },
            )
            raise

        def _compute_weighted_text_ce_loss(model_outputs, ce_inputs):
            raw_loss = getattr(model_outputs, "loss", None)
            if raw_loss is None:
                raise ValueError("CoMT training requires the base model to return `outputs.loss`.")
            think_weight = float(getattr(self.finetuning_args, "think_output_weight", 1.0))
            zero_prob = float(getattr(self.finetuning_args, "think_weight_zero_prob", 0.0))
            warmup_steps = int(getattr(self.finetuning_args, "think_weight_warmup_steps", 0))
            current_step = int(getattr(getattr(self, "state", None), "global_step", 0))

            # After warmup, randomly zero think weight for a fraction of samples.
            stochastic_active = zero_prob > 0.0 and current_step >= warmup_steps
            needs_custom_ce = (
                "labels" in ce_inputs
                and getattr(model_outputs, "logits", None) is not None
                and (think_weight < 0.999 or stochastic_active)
            )
            if needs_custom_ce:
                if stochastic_active:
                    batch_size = ce_inputs["labels"].shape[0]
                    device = ce_inputs["labels"].device
                    zero_mask = torch.rand(batch_size, device=device) < zero_prob
                    per_sample_weights = torch.where(
                        zero_mask,
                        torch.zeros(batch_size, device=device),
                        torch.full((batch_size,), think_weight, device=device),
                    )
                    raw_loss = compute_think_weighted_ce_loss(
                        model_outputs.logits,
                        ce_inputs["labels"],
                        self.processing_class,
                        per_sample_weights,
                        ignore_index=IGNORE_INDEX,
                    )
                else:
                    raw_loss = compute_think_weighted_ce_loss(
                        model_outputs.logits,
                        ce_inputs["labels"],
                        self.processing_class,
                        think_weight,
                        ignore_index=IGNORE_INDEX,
                    )
            return float(getattr(self.finetuning_args, "ce_loss_weight", 1.0)) * raw_loss

        text_ce_loss = _compute_weighted_text_ce_loss(outputs, model_inputs)

        anchor_out = {
            "sam_bce_loss": text_ce_loss.new_zeros(()),
            "sam_dice_loss": text_ce_loss.new_zeros(()),
            "sam_alignment_loss": text_ce_loss.new_zeros(()),
            "sam_active": text_ce_loss.new_zeros(()),
            "pointer_ref_loss": text_ce_loss.new_zeros(()),
            "pointer_ref_n": text_ce_loss.new_zeros(()),
            "pointer_ref_correct": text_ce_loss.new_zeros(()),
        }
        _ptr_kwargs = {}
        if bool(getattr(self.finetuning_args, "enable_pointer_head", False)):
            _ptr_kwargs = dict(
                pointer_targets=inputs.get("pointer_targets"),
                pointer_token_id=self._resolve_pointer_token_id(),
            )
        if run_anchor_supervision:
            if getattr(self.finetuning_args, "finetuning_type", None) == "lora":
                anchor_out = self.anchor_supervisor(
                    input_ids=inputs["input_ids"],
                    hidden_states=outputs.hidden_states[-1],
                    labels=inputs.get("labels"),
                    images=inputs.get("images"),
                    sam3_segment_prompts=inputs.get("sam3_segment_prompts"),
                    sam3_precomputed_masks_file=inputs.get("sam3_precomputed_masks_file"),
                    **_ptr_kwargs,
                )
            else:
                anchor_device_type = (
                    text_ce_loss.device.type
                    if isinstance(text_ce_loss.device.type, str) and text_ce_loss.device.type != "mps"
                    else "cpu"
                )
                # The frozen anchor teachers are target generators, not throughput-critical
                # trainable blocks. Keep them in fp32 to avoid unstable GEMMs under AMP.
                with torch.autocast(device_type=anchor_device_type, enabled=False):
                    anchor_out = self.anchor_supervisor(
                        input_ids=inputs["input_ids"],
                        hidden_states=outputs.hidden_states[-1],
                        labels=inputs.get("labels"),
                        images=inputs.get("images"),
                        sam3_segment_prompts=inputs.get("sam3_segment_prompts"),
                        sam3_precomputed_masks_file=inputs.get("sam3_precomputed_masks_file"),
                        **_ptr_kwargs,
                    )

        anchor_loss_weight = float(getattr(self.finetuning_args, "anchor_loss_weight", 0.0))
        anchor_sam_weight = float(getattr(self.finetuning_args, "anchor_sam_weight", 1.0))
        object_depth_weight = float(getattr(self.finetuning_args, "object_depth_weight", 0.0))
        anchor_dino_weight = float(getattr(self.finetuning_args, "anchor_dino_weight", 0.0))
        combined_anchor_loss = anchor_loss_weight * (anchor_sam_weight * anchor_out["sam_alignment_loss"])
        # v86 <|sam_empty|>: spans that found nothing carry no mask, so the decoder loss above
        # never sees them. This is their whole grounding signal; without it the pads before
        # <|sam_empty|> get shaped by CE alone and stay indistinguishable from the ones before
        # <|sam_end|>, which is exactly the decision inference has to make from them.
        sam_empty_weight = float(getattr(self.finetuning_args, "sam_empty_loss_weight", 0.0))
        combined_sam_empty_loss = sam_empty_weight * anchor_out.get(
            "sam_empty_loss", text_ce_loss.new_zeros(())
        )
        combined_object_depth_loss = object_depth_weight * anchor_out.get("object_depth_loss", text_ce_loss.new_zeros(()))
        combined_dino_loss = anchor_dino_weight * anchor_out.get("dino_loss", text_ce_loss.new_zeros(()))
        gist_dino_weight = float(getattr(self.finetuning_args, "anchor_gist_dino_weight", 0.0))
        gist_depth_weight = float(getattr(self.finetuning_args, "anchor_gist_depth_weight", 0.0))
        combined_gist_loss = (
            gist_dino_weight * anchor_out.get("gist_dino_loss", text_ce_loss.new_zeros(()))
            + gist_depth_weight * anchor_out.get("gist_depth_loss", text_ce_loss.new_zeros(()))
        )
        pointer_ref_loss = float(getattr(self.finetuning_args, "pointer_loss_weight", 0.1)) * anchor_out.get(
            "pointer_ref_loss", text_ce_loss.new_zeros(())
        )
        pointer_ref_n = int(anchor_out.get("pointer_ref_n", text_ce_loss.new_zeros(())).item())
        pointer_ref_correct = int(anchor_out.get("pointer_ref_correct", text_ce_loss.new_zeros(())).item())
        loss = text_ce_loss + combined_anchor_loss + combined_object_depth_loss + combined_dino_loss + combined_gist_loss + pointer_ref_loss + combined_sam_empty_loss
        if self.is_world_process_zero() and (int(self.state.global_step) % max(1, int(self.args.logging_steps)) == 0):
            print(
                f"TextCE: {text_ce_loss.item():.4f}; "
                f"SAMBCE: {anchor_out['sam_bce_loss'].item():.4f}; "
                f"SAMDice: {anchor_out['sam_dice_loss'].item():.4f}; "
                f"SAMAlign: {anchor_out['sam_alignment_loss'].item():.4f}; "
                f"SamEmpty: {float(anchor_out.get('sam_empty_loss', 0.0) or 0.0):.4f}; "
                f"SamEmptyActive: {float(anchor_out.get('sam_empty_active', 0.0) or 0.0):.0f}; "
                f"SAMActive: {anchor_out['sam_active'].item():.0f}; "
                f"ObjDepth: {anchor_out.get('object_depth_loss', text_ce_loss.new_zeros(())).item():.4f}; "
                f"ObjDepthActive: {anchor_out.get('object_depth_active', text_ce_loss.new_zeros(())).item():.0f}; "
                f"Dino: {anchor_out.get('dino_loss', text_ce_loss.new_zeros(())).item():.4f}; "
                f"DinoActive: {anchor_out.get('dino_active', text_ce_loss.new_zeros(())).item():.0f}; "
                f"GistDino: {anchor_out.get('gist_dino_loss', text_ce_loss.new_zeros(())).item():.4f}; "
                f"GistDepth: {anchor_out.get('gist_depth_loss', text_ce_loss.new_zeros(())).item():.4f}; "
                f"GistDinoActive: {anchor_out.get('gist_dino_active', text_ce_loss.new_zeros(())).item():.0f}; "
                f"AnchorWeighted: {combined_anchor_loss.item():.4f}; "
                f"PtrRef: {pointer_ref_loss.item():.4f}; "
                f"PtrAcc: {(pointer_ref_correct / pointer_ref_n) if pointer_ref_n else float('nan'):.2f}({pointer_ref_n}); "
                f"Total: {loss.item():.4f}"
            )

        if wandb is not None:
            try:
                if self.is_world_process_zero():
                    step = int(self.state.global_step)
                    if step != self._last_wandb_step:
                        wandb.log(
                            {
                                "loss/text_ce_loss": text_ce_loss.item(),
                                "loss/sam_bce_loss": anchor_out["sam_bce_loss"].item(),
                                "loss/sam_dice_loss": anchor_out["sam_dice_loss"].item(),
                                "loss/sam_alignment_loss": anchor_out["sam_alignment_loss"].item(),
                                "loss/anchor_weighted_loss": combined_anchor_loss.item(),
                                "loss/total_loss": loss.item(),
                                "anchor/sam_active": anchor_out["sam_active"].item(),
                                # ── v80-era channels (global/local DINO field recon, object depth,
                                #    gdepth gist, projptr pointer) — added 2026-09-12 ──
                                "loss/gdino_field_recon": anchor_out.get("gist_dino_loss", text_ce_loss.new_zeros(())).item(),
                                "loss/gdepth_field_recon": anchor_out.get("gist_depth_loss", text_ce_loss.new_zeros(())).item(),
                                "loss/dino_object_recon": anchor_out.get("dino_loss", text_ce_loss.new_zeros(())).item(),
                                "loss/object_depth_loss": anchor_out.get("object_depth_loss", text_ce_loss.new_zeros(())).item(),
                                "loss/pointer_ref_loss": pointer_ref_loss.item(),
                                "loss/dino_weighted_loss": combined_dino_loss.item(),
                                "loss/gist_weighted_loss": combined_gist_loss.item(),
                                "loss/object_depth_weighted_loss": combined_object_depth_loss.item(),
                                "loss/sam_empty_loss": float(anchor_out.get("sam_empty_loss", 0.0) or 0.0),
                                "loss/sam_empty_active": float(anchor_out.get("sam_empty_active", 0.0) or 0.0),
                                "anchor/dino_active": anchor_out.get("dino_active", text_ce_loss.new_zeros(())).item(),
                                "anchor/gist_dino_active": anchor_out.get("gist_dino_active", text_ce_loss.new_zeros(())).item(),
                                "anchor/object_depth_active": anchor_out.get("object_depth_active", text_ce_loss.new_zeros(())).item(),
                                **({"pointer/ref_accuracy": pointer_ref_correct / pointer_ref_n,
                                    "pointer/ref_n": pointer_ref_n} if pointer_ref_n else {}),
                            },
                            step=step,
                        )
                        self._last_wandb_step = step
            except Exception:
                pass

        if return_outputs:
            return loss, outputs
        return loss

    @override
    def prediction_step(
        self,
        model: "torch.nn.Module",
        inputs: dict[str, Union["torch.Tensor", Any]],
        prediction_loss_only: bool,
        ignore_keys: Optional[list[str]] = None,
        **gen_kwargs,
    ) -> tuple[Optional[float], Optional["torch.Tensor"], Optional["torch.Tensor"]]:
        r"""Remove the prompt part in the generated tokens.

        Subclass and override to inject custom behavior.
        """
        if self.args.predict_with_generate:  # do not pass labels to model when generate
            labels = inputs.pop("labels", None)
        else:
            labels = inputs.get("labels")

        loss, generated_tokens, _ = super().prediction_step(
            model, inputs, prediction_loss_only=prediction_loss_only, ignore_keys=ignore_keys, **gen_kwargs
        )
        if generated_tokens is not None and self.args.predict_with_generate:
            generated_tokens[:, : inputs["input_ids"].size(-1)] = self.processing_class.pad_token_id
            generated_tokens = generated_tokens.contiguous()

        return loss, generated_tokens, labels

    def save_predictions(
        self, dataset: "Dataset", predict_results: "PredictionOutput", skip_special_tokens: bool = True
    ) -> None:
        r"""Save model predictions to `output_dir`.

        A custom behavior that not contained in Seq2SeqTrainer.
        """
        if not self.is_world_process_zero():
            return

        output_prediction_file = os.path.join(self.args.output_dir, "generated_predictions.jsonl")
        logger.info_rank0(f"Saving prediction results to {output_prediction_file}")

        labels = np.where(
            predict_results.label_ids != IGNORE_INDEX, predict_results.label_ids, self.processing_class.pad_token_id
        )
        preds = np.where(
            predict_results.predictions != IGNORE_INDEX,
            predict_results.predictions,
            self.processing_class.pad_token_id,
        )

        for i in range(len(preds)):
            pad_len = np.nonzero(preds[i] != self.processing_class.pad_token_id)[0]
            if len(pad_len):  # move pad token to last
                preds[i] = np.concatenate((preds[i][pad_len[0] :], preds[i][: pad_len[0]]), axis=-1)

        decoded_inputs = self.processing_class.batch_decode(dataset["input_ids"], skip_special_tokens=False)
        decoded_preds = self.processing_class.batch_decode(preds, skip_special_tokens=skip_special_tokens)
        decoded_labels = self.processing_class.batch_decode(labels, skip_special_tokens=skip_special_tokens)

        with open(output_prediction_file, "w", encoding="utf-8") as f:
            for text, pred, label in zip(decoded_inputs, decoded_preds, decoded_labels):
                f.write(json.dumps({"prompt": text, "predict": pred, "label": label}, ensure_ascii=False) + "\n")

    @override
    def save_model(self, output_dir: Optional[str] = None, _internal_call: bool = False):
        super().save_model(output_dir=output_dir, _internal_call=_internal_call)
        if not self.is_world_process_zero() or self.anchor_supervisor is None:
            return
        save_dir = output_dir or self.args.output_dir
        anchor_model = self._unwrap_anchor_supervisor()
        anchor_path = os.path.join(save_dir, "anchor_supervisor.bin")
        torch.save(anchor_model.state_dict(), anchor_path)
        logger.info_rank0(f"Anchor supervisor saved at: {anchor_path}")

    @override
    def _save(self, output_dir: Optional[str] = None, state_dict: Optional[dict[str, torch.Tensor]] = None):
        super()._save(output_dir=output_dir, state_dict=state_dict)
        if not self.is_world_process_zero() or self.anchor_supervisor is None:
            return
        save_dir = output_dir or self.args.output_dir
        anchor_model = self._unwrap_anchor_supervisor()
        anchor_path = os.path.join(save_dir, "anchor_supervisor.bin")
        torch.save(anchor_model.state_dict(), anchor_path)
        logger.info_rank0(f"Anchor supervisor saved at: {anchor_path}")

    @override
    def _load_optimizer_and_scheduler(self, checkpoint):
        try:
            return super()._load_optimizer_and_scheduler(checkpoint)
        except ValueError as exc:
            msg = str(exc)
            optimizer_group_mismatch = (
                "parameter group that doesn't match the size of optimizer's group" in msg
                or "different number of parameter groups" in msg
            )
            if not optimizer_group_mismatch:
                raise

            logger.warning_rank0(
                "Skipping optimizer/scheduler state load because the checkpoint optimizer groups are "
                "incompatible with the current trainable parameter set. This usually happens after "
                "changing CoMT anchor architecture, such as SAM prompt structure or projection modules. "
                f"Checkpoint: {checkpoint}. Original error: {msg}"
            )
            logger.warning_rank0(
                "Model weights will still be loaded from checkpoint, but optimizer/scheduler will restart fresh. "
                "Use a new `output_dir` or set `overwrite_output_dir: true` to avoid automatic resume."
            )
            return

    @override
    def _load_from_checkpoint(self, resume_from_checkpoint: str, model=None):
        super()._load_from_checkpoint(resume_from_checkpoint, model=model)
        if self.anchor_supervisor is None:
            return
        anchor_path = os.path.join(resume_from_checkpoint, "anchor_supervisor.bin")
        if not os.path.isfile(anchor_path):
            logger.warning_rank0(f"Anchor supervisor not found at: {anchor_path}")
            return
        anchor_model = self._unwrap_anchor_supervisor()
        state_dict = torch.load(anchor_path, map_location="cpu")
        missing, unexpected = anchor_model.load_state_dict(state_dict, strict=False)
        if missing or unexpected:
            logger.warning_rank0(
                f"Anchor supervisor loaded with missing={missing} unexpected={unexpected}."
            )
        else:
            logger.info_rank0(f"Anchor supervisor loaded from: {anchor_path}")
