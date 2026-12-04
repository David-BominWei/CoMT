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
# v86: closes a SAM span whose probe found nothing. The model chooses it over <|sam_end|>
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
VT_START_TOKEN = "<|vt_start|>"
VT_END_TOKEN = "<|vt_end|>"
VT_PAD_TOKEN = "<|vt_pad|>"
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
    """[q25 port, 2026-11-21] Let Qwen2.5-VL's get_rope_index accept the CoMT 4D additive bottleneck mask.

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
    """[transformers 5, 2026-12-04] Let Qwen3-VL's get_rope_index accept the CoMT 4D additive bottleneck mask.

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
    """[q7b port, 2026-11-22] Skip optimizer steps whose gradients are inf/NaN under DeepSpeed ZeRO-1/2 in bf16.

    DeepSpeed (0.16.9, stage_1_and_2.py step()) runs check_overflow() only when `self.dtype == torch.float16`; in bf16 a
    single non-finite gradient is applied and every weight is NaN from then on. Seen in the Qwen2.5-VL-7B SFT on
    2026-11-21: grads inf/NaN at optimizer step 155 with a finite loss (3.08); the logged grad_norm was sqrt(2), i.e. two
    param groups each reporting -1 (DeepSpeed's inf/nan marker); loss 0.0 / TextCE nan for the remaining 245 steps.
    This wrapper runs the same inf/NaN check for bf16 so DeepSpeed takes its skip path ("OVERFLOW! ... Skipping step",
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
        visual_token_bridge=None,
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
            
        self._only_update_new_token_rows = getattr(finetuning_args, "apply_embed_lr", False)
        if self._only_update_new_token_rows:
            logger.info_rank0("CustomSeq2SeqTrainer: only updating new token rows in embedding/lm_head.")
        
        self._new_token_ids = None
        if self._only_update_new_token_rows:
            self._new_token_ids = self._build_new_token_ids()
            
        self.model_args = model_args
        self._last_wandb_step = -1
        self._anchor_special_token_ids = None
        self._visual_placeholder_token_ids = None
        self._qwen_vl_recompute_position_ids_logged = False
        self.visual_token_bridge = visual_token_bridge
        if self.visual_token_bridge is not None and hasattr(self, "accelerator") and self.accelerator is not None:
            self.visual_token_bridge.to(self.accelerator.device)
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
        embedding in bfloat16.  When stage-2 assigns dcode token IDs to those phantom rows,
        the backproj pass (which passes inputs_embeds without input_ids) triggers false-positive
        image-token matches in get_placeholder_mask(), causing a 'tokens != features' crash.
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

    def _visual_token_block_requested(self) -> bool:
        return bool(
            getattr(self.finetuning_args, "enable_visual_token_block", False)
            and self.visual_token_bridge is not None
        )

    def _inline_teacher_rerun_requested(self) -> bool:
        return bool(
            getattr(self.finetuning_args, "enable_inline_teacher_rerun", False)
            and self.visual_token_bridge is not None
            and self.anchor_supervisor is not None
            and getattr(self.finetuning_args, "enable_anchor_tokens", False)
        )

    def _inline_usage_ablation_requested(self) -> bool:
        return bool(
            getattr(self.finetuning_args, "enable_inline_usage_ablation", False)
            and self.anchor_supervisor is not None
            and getattr(self.finetuning_args, "enable_anchor_tokens", False)
        )

    def _should_run_inline_usage_ablation(self) -> bool:
        if not self._inline_usage_ablation_requested():
            return False
        interval = max(1, int(getattr(self.finetuning_args, "inline_usage_ablation_interval", 1)))
        current_step = int(getattr(getattr(self, "state", None), "global_step", 0))
        return ((current_step + 1) % interval) == 0

    def _ground_pressure_weights(self):
        """Return (mu, lambda): main image-CE weight and inject-only (v34) CE weight for the current step.
        Curve: warmup(mu=1) -> ramp mu down / lambda up -> hold peak -> relax mu up / lambda down to floor."""
        fa = self.finetuning_args
        lam_default = float(getattr(fa, "v34_inject_ce_weight", 1.0))
        if not bool(getattr(fa, "enable_ground_pressure", False)):
            return 1.0, lam_default
        step = int(getattr(getattr(self, "state", None), "global_step", 0))
        warm = int(getattr(fa, "ground_pressure_warmup_steps", 200))
        ramp = max(1, int(getattr(fa, "ground_pressure_ramp_steps", 300)))
        hold = int(getattr(fa, "ground_pressure_hold_steps", 600))
        mu_min = float(getattr(fa, "ground_pressure_mu_min", 0.1))
        mu_fin = float(getattr(fa, "ground_pressure_mu_final", 1.0))
        lam_max = float(getattr(fa, "ground_pressure_lambda_max", 2.0))
        lam_flr = float(getattr(fa, "ground_pressure_lambda_floor", 1.0))
        if step < warm:
            return 1.0, lam_default
        t = step - warm
        if t < ramp:                                   # ramp DOWN mu, UP lambda
            f = t / ramp
            return 1.0 - f * (1.0 - mu_min), lam_default + f * (lam_max - lam_default)
        t -= ramp
        if t < hold:                                   # hold peak pressure
            return mu_min, lam_max
        t -= hold
        if t < ramp:                                   # relax: mu back up, lambda down to floor
            f = t / ramp
            return mu_min + f * (mu_fin - mu_min), lam_max - f * (lam_max - lam_flr)
        return mu_fin, lam_flr                         # persistent floor

    def _build_visual_token_block(self, *args, **kwargs):
        anchor_out = kwargs.get("anchor_out")
        if anchor_out is None:
            return None

        visual_depth_latents = anchor_out.get("visual_depth_latents")
        visual_sam_latents = anchor_out.get("visual_sam_latents")
        if visual_depth_latents is None or visual_sam_latents is None:
            return None
        if len(visual_depth_latents) != len(visual_sam_latents):
            raise ValueError(
                "Visual token export lists must have matching batch size, got "
                f"{len(visual_depth_latents)} depth samples and {len(visual_sam_latents)} SAM samples."
            )

        teacher_mode = str(getattr(self.finetuning_args, "visual_token_teacher_mode", "continuous")).strip().lower()
        per_sample_tokens = []
        for depth_tokens, sam_tokens in zip(visual_depth_latents, visual_sam_latents, strict=True):
            if teacher_mode == "continuous":
                sample_tokens = self.visual_token_bridge.forward_teacher(
                    depth_tokens=depth_tokens,
                    sam_tokens=sam_tokens,
                )
            else:
                raise ValueError(f"Unsupported visual teacher mode for v14A: {teacher_mode!r}.")
            per_sample_tokens.append(sample_tokens)

        if len(per_sample_tokens) == 0:
            hidden_size = int(getattr(self.visual_token_bridge, "hidden_size", 0))
            total_budget = int(getattr(self.visual_token_bridge, "total_budget", 0))
            return self.visual_token_bridge.null_token.new_zeros((0, total_budget, hidden_size))
        return torch.stack(per_sample_tokens, dim=0)

    def _get_visual_placeholder_token_ids(self) -> dict[str, Optional[int]]:
        cached_ids = getattr(self, "_visual_placeholder_token_ids", None)
        if cached_ids is not None:
            return cached_ids

        cached_ids = {
            "vt_start": self._resolve_special_token_id(VT_START_TOKEN),
            "vt_pad": self._resolve_special_token_id(VT_PAD_TOKEN),
            "vt_end": self._resolve_special_token_id(VT_END_TOKEN),
        }
        self._visual_placeholder_token_ids = cached_ids
        return cached_ids

    def _replace_visual_placeholder_embeddings(
        self,
        inputs_embeds: Optional[torch.Tensor],
        input_ids: Optional[torch.Tensor],
        visual_tokens: Optional[torch.Tensor],
    ) -> Optional[torch.Tensor]:
        if inputs_embeds is None or input_ids is None or visual_tokens is None:
            return inputs_embeds
        if visual_tokens.dim() == 2:
            visual_tokens = visual_tokens.unsqueeze(0)

        token_ids = self._get_visual_placeholder_token_ids()
        missing = [name for name, token_id in token_ids.items() if token_id is None]
        if missing:
            raise ValueError(
                "Missing visual placeholder special tokens required for runtime reinjection: " + ", ".join(missing)
            )

        vt_start_id = int(token_ids["vt_start"])
        vt_pad_id = int(token_ids["vt_pad"])
        vt_end_id = int(token_ids["vt_end"])
        total_budget = int(getattr(self.finetuning_args, "visual_token_total_budget", int(visual_tokens.size(1))))

        replaced_embeds = inputs_embeds.clone()
        batch_size = int(input_ids.size(0))
        if int(visual_tokens.size(0)) != batch_size:
            raise ValueError(
                f"Visual token block batch size must match `input_ids`, got {int(visual_tokens.size(0))} "
                f"visual samples and {batch_size} input rows."
            )

        for sample_idx in range(batch_size):
            sample_ids = input_ids[sample_idx]
            sample_pad_positions = torch.nonzero(sample_ids == vt_pad_id, as_tuple=False).flatten()
            if int(sample_pad_positions.numel()) != total_budget:
                raise ValueError(
                    "Each sample must contain exactly `visual_token_total_budget` `<|vt_pad|>` placeholders, got "
                    f"{int(sample_pad_positions.numel())} for sample {sample_idx} and budget {total_budget}."
                )

            sample_start_positions = torch.nonzero(sample_ids == vt_start_id, as_tuple=False).flatten()
            sample_end_positions = torch.nonzero(sample_ids == vt_end_id, as_tuple=False).flatten()
            if int(sample_start_positions.numel()) != 1 or int(sample_end_positions.numel()) != 1:
                raise ValueError(
                    "Each sample must contain exactly one `<|vt_start|>` and one `<|vt_end|>` token for v14A "
                    f"runtime replacement, got start={int(sample_start_positions.numel())}, "
                    f"end={int(sample_end_positions.numel())} on sample {sample_idx}."
                )
            if int(sample_start_positions[0].item()) >= int(sample_pad_positions[0].item()) or int(
                sample_pad_positions[-1].item()
            ) >= int(sample_end_positions[0].item()):
                raise ValueError(
                    f"Visual placeholder block must be ordered as `<|vt_start|> <|vt_pad|>* <|vt_end|>` "
                    f"for sample {sample_idx}."
                )

            replaced_embeds[sample_idx, sample_pad_positions, :] = visual_tokens[sample_idx].to(
                device=replaced_embeds.device,
                dtype=replaced_embeds.dtype,
            )

        return replaced_embeds

    def _select_visual_kl_positions(
        self,
        input_ids: Optional[torch.Tensor],
        labels: Optional[torch.Tensor] = None,
        vt_end_id: Optional[int] = None,
    ) -> Optional[torch.Tensor]:
        # Phase 0 intentionally keeps this as a no-op.
        return None

    @staticmethod
    def _find_active_anchor_pad_spans(
        input_ids: torch.Tensor,
        *,
        start_id: Optional[int],
        end_id: Optional[int],
        pad_id: Optional[int],
        labels: Optional[torch.Tensor] = None,
        use_response_only: bool = True,
    ) -> list[list[torch.Tensor]]:
        if start_id is None or end_id is None or pad_id is None:
            return [[] for _ in range(int(input_ids.size(0)))]

        batch_spans: list[list[torch.Tensor]] = []
        for sample_idx in range(int(input_ids.size(0))):
            sample_ids = input_ids[sample_idx]
            sample_labels = labels[sample_idx] if labels is not None else None
            valid_mask = None
            if use_response_only and sample_labels is not None:
                valid_mask = sample_labels.ne(IGNORE_INDEX)

            seq_len = int(sample_ids.size(0))
            spans: list[torch.Tensor] = []
            pos = 0
            while pos < seq_len:
                if int(sample_ids[pos].item()) != int(start_id):
                    pos += 1
                    continue

                end_pos = pos + 1
                while end_pos < seq_len and int(sample_ids[end_pos].item()) != int(end_id):
                    end_pos += 1
                if end_pos >= seq_len:
                    break

                span_valid = True
                if valid_mask is not None:
                    span_valid = bool(valid_mask[pos].item()) or bool(valid_mask[end_pos].item())
                    if not span_valid and end_pos > pos + 1:
                        span_valid = bool(valid_mask[pos + 1 : end_pos].any().item())

                if span_valid:
                    span_ids = sample_ids[pos + 1 : end_pos]
                    local_pad = torch.nonzero(span_ids == int(pad_id), as_tuple=False).flatten()
                    if local_pad.numel() > 0:
                        pad_positions = local_pad + (pos + 1)
                        if valid_mask is not None:
                            pad_positions = pad_positions[valid_mask.index_select(0, pad_positions)]
                        if pad_positions.numel() > 0:
                            spans.append(pad_positions)

                pos = end_pos + 1

            batch_spans.append(spans)

        return batch_spans

    def _replace_inline_anchor_embeddings(
        self,
        inputs_embeds: Optional[torch.Tensor],
        input_ids: Optional[torch.Tensor],
        labels: Optional[torch.Tensor],
        anchor_out: Optional[dict[str, Any]],
    ) -> Optional[torch.Tensor]:
        if inputs_embeds is None or input_ids is None or anchor_out is None or self.visual_token_bridge is None:
            return inputs_embeds

        active_spans = self._get_active_inline_anchor_pad_spans(input_ids=input_ids, labels=labels)
        if active_spans is None:
            return inputs_embeds
        sam_spans = active_spans["sam"]
        depth_spans = active_spans["depth"]

        visual_sam_latents = anchor_out.get("visual_sam_latents") or [None] * int(input_ids.size(0))
        visual_depth_latents = anchor_out.get("visual_depth_latents") or [None] * int(input_ids.size(0))
        if len(visual_sam_latents) != int(input_ids.size(0)) or len(visual_depth_latents) != int(input_ids.size(0)):
            raise ValueError("Inline visual-latent exports must match the batch size.")

        mix_alpha = float(getattr(self.finetuning_args, "inline_teacher_mix_alpha", 0.1))
        teacher_mode = str(getattr(self.finetuning_args, "inline_teacher_mode", "residual_mix")).strip().lower()
        if teacher_mode != "residual_mix":
            raise ValueError(f"Unsupported inline teacher mode: {teacher_mode!r}.")

        replaced_embeds = inputs_embeds.clone()
        for sample_idx in range(int(input_ids.size(0))):
            teacher_states = self.visual_token_bridge.build_teacher_inline_states(
                depth_tokens=visual_depth_latents[sample_idx],
                sam_tokens=visual_sam_latents[sample_idx],
            )
            sample_sam_states = teacher_states["sam"]
            sample_depth_states = teacher_states["depth"]

            if int(sample_sam_states.size(0)) != len(sam_spans[sample_idx]):
                raise ValueError(
                    f"SAM inline teacher states must match active SAM span count for sample {sample_idx}, got "
                    f"{int(sample_sam_states.size(0))} states and {len(sam_spans[sample_idx])} spans."
                )
            if int(sample_depth_states.size(0)) != len(depth_spans[sample_idx]):
                raise ValueError(
                    f"Depth inline teacher states must match active depth span count for sample {sample_idx}, got "
                    f"{int(sample_depth_states.size(0))} states and {len(depth_spans[sample_idx])} spans."
                )

            for span_idx, pad_positions in enumerate(sam_spans[sample_idx]):
                teacher_state = sample_sam_states[span_idx].unsqueeze(0).expand(int(pad_positions.numel()), -1)
                original_state = replaced_embeds[sample_idx].index_select(0, pad_positions)
                mixed_state = (1.0 - mix_alpha) * original_state + mix_alpha * teacher_state.to(
                    device=original_state.device,
                    dtype=original_state.dtype,
                )
                replaced_embeds[sample_idx, pad_positions, :] = mixed_state

            for span_idx, pad_positions in enumerate(depth_spans[sample_idx]):
                teacher_state = sample_depth_states[span_idx].unsqueeze(0).expand(int(pad_positions.numel()), -1)
                original_state = replaced_embeds[sample_idx].index_select(0, pad_positions)
                mixed_state = (1.0 - mix_alpha) * original_state + mix_alpha * teacher_state.to(
                    device=original_state.device,
                    dtype=original_state.dtype,
                )
                replaced_embeds[sample_idx, pad_positions, :] = mixed_state

        return replaced_embeds

    def _get_active_inline_anchor_pad_spans(
        self,
        *,
        input_ids: Optional[torch.Tensor],
        labels: Optional[torch.Tensor],
    ) -> Optional[dict[str, list[list[torch.Tensor]]]]:
        if input_ids is None:
            return None

        anchor_model = self._unwrap_anchor_supervisor()
        if anchor_model is None:
            return None

        token_ids = self._get_anchor_special_token_ids()
        sam_branch = getattr(anchor_model, "sam_branch", None)
        depth_branch = getattr(anchor_model, "depth_branch", None)
        sam_spans = self._find_active_anchor_pad_spans(
            input_ids,
            start_id=token_ids.get("sam_start"),
            end_id=token_ids.get("sam_end"),
            pad_id=token_ids.get("sam_pad"),
            labels=labels,
            use_response_only=bool(getattr(sam_branch, "use_response_only", True)),
        )
        depth_spans = self._find_active_anchor_pad_spans(
            input_ids,
            start_id=token_ids.get("depth_start"),
            end_id=token_ids.get("depth_end"),
            pad_id=token_ids.get("depth_pad"),
            labels=labels,
            use_response_only=bool(getattr(depth_branch, "use_response_only", True)),
        )
        return {
            "sam": sam_spans,
            "depth": depth_spans,
        }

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

    def _build_point_carrier_pairs(self, input_ids, pass1_finals, labels, pointer_targets, base_T):
        """v49p point re-injection. For each <point> group, write the REFERENCED SAM anchor's
        pooled pass-1 hidden into that group's <point_pad> carrier positions. The reference is
        the same (opener_k -> span ordinal) mapping the pointer head is supervised on
        (v49_pointer_tag_idx). Returns (flat_index_tensors, feat_tensors) to append to the v34
        index_put — an INLINE grounded carrier at the co-reference site, filled only in the
        image-blind forward. Returns ([], []) when disabled or nothing applies."""
        if input_ids is None or pass1_finals is None or not pointer_targets:
            return [], []
        point_id = self._resolve_special_token_id(str(getattr(self.finetuning_args, "pointer_token", "<point>")))
        ppad_id = self._resolve_special_token_id(str(getattr(self.finetuning_args, "point_pad_token", "<point_pad>")))
        if point_id is None or ppad_id is None:
            return [], []
        token_ids = self._get_anchor_special_token_ids()
        sam_spans = self._find_active_anchor_pad_spans(
            input_ids,
            start_id=token_ids.get("sam_start"),
            end_id=token_ids.get("sam_end"),
            pad_id=token_ids.get("sam_pad"),
            labels=labels,
            use_response_only=True,
        )
        pool = str(getattr(self.finetuning_args, "point_reinjection_pool", "mean"))
        detach = bool(getattr(self.finetuning_args, "v34_detach_consume", False))
        idx_out, val_out = [], []
        B, T = int(input_ids.size(0)), int(input_ids.size(1))
        for b in range(B):
            targets = pointer_targets[b] if b < len(pointer_targets) else None
            if not targets:
                continue
            spans = sam_spans[b] if b < len(sam_spans) else []
            if not spans:
                continue
            ids_row = input_ids[b]
            h_row = pass1_finals[b]
            openers = torch.nonzero(ids_row == point_id, as_tuple=False).flatten()
            if labels is not None:
                # openers KEEP CE (real reasoning tokens), so labels!=IGNORE selects RESPONSE
                # openers only — matching the text-order alignment of v49_pointer_tag_idx.
                valid = labels[b].ne(IGNORE_INDEX)
                openers = openers[valid[openers]]
            n = min(int(openers.numel()), len(targets))
            for k in range(n):
                t = int(targets[k])
                if t < 0 or t >= len(spans):
                    continue  # grounding-mismatch: pointer target has no emitted span -> skip
                op = int(openers[k].item())
                carriers = []
                j = op + 1
                while j < T and int(ids_row[j].item()) == ppad_id:
                    carriers.append(j)
                    j += 1
                if not carriers:
                    continue  # old (unexpanded) format: opener with no <point_pad> carriers
                src_pos = spans[t].to(device=h_row.device)
                feat = h_row.index_select(0, src_pos)
                feat = feat[-1] if pool == "last" else feat.mean(dim=0)
                if detach:
                    feat = feat.detach()
                car_t = torch.tensor(carriers, device=input_ids.device, dtype=torch.long)
                idx_out.append(car_t + b * base_T)
                val_out.append(feat.unsqueeze(0).expand(len(carriers), -1))
        return idx_out, val_out

    def _compute_pointer_reference_loss(
        self,
        input_ids: Optional[torch.Tensor],
        hidden_states: Optional[torch.Tensor],
        labels: Optional[torch.Tensor],
        pointer_targets,
    ) -> tuple[Optional[torch.Tensor], int, int]:
        """v49 pointer-reference CE: for each <point> token, dot-product (via the pointer head)
        between its hidden state and each PRIOR SAM anchor span's mean pad hidden; CE against
        the data-annotated target span ordinal. Returns (loss|None, n_pointers, n_correct)."""
        if input_ids is None or hidden_states is None or not pointer_targets:
            return None, 0, 0
        anchor_model = self._unwrap_anchor_supervisor()
        head = getattr(anchor_model, "pointer_head", None) if anchor_model is not None else None
        point_id = self._resolve_pointer_token_id()
        if head is None or point_id is None:
            return None, 0, 0
        token_ids = self._get_anchor_special_token_ids()
        span_lists = self._find_active_anchor_pad_spans(
            input_ids,
            start_id=token_ids.get("sam_start"),
            end_id=token_ids.get("sam_end"),
            pad_id=token_ids.get("sam_pad"),
            labels=labels,
            use_response_only=True,
        )
        # Gather every pointer query and every anchor key across the batch, then make EXACTLY
        # ONE head call — multiple separate forwards through DDP-hooked params trip
        # "Expected to mark a variable ready only once" under find_unused_parameters.
        q_hs: list[torch.Tensor] = []
        k_hs: list[torch.Tensor] = []
        entries: list[tuple[int, int, int, int, list[int]]] = []  # (key_off, n_spans, tgt, ppos, span_firsts)
        total_keys = 0
        for row in range(int(input_ids.size(0))):
            targets = pointer_targets[row] if row < len(pointer_targets) else None
            if not targets:
                continue
            spans = span_lists[row] if row < len(span_lists) else []
            if not spans:
                continue
            ids_row = input_ids[row]
            h_row = hidden_states[row]
            ppos = torch.nonzero(ids_row == point_id, as_tuple=False).flatten()
            if labels is not None:
                valid = labels[row].ne(IGNORE_INDEX)
                ppos = ppos[valid[ppos]]
            n = min(int(ppos.numel()), len(targets))
            if n == 0:
                continue
            span_first = [int(s.min().item()) for s in spans]
            row_entries = []
            for i in range(n):
                t = int(targets[i])
                p = int(ppos[i].item())
                if t < 0 or t >= len(spans) or span_first[t] >= p:
                    continue
                row_entries.append((t, p))
            if not row_entries:
                continue
            off = total_keys
            k_hs.extend(h_row.index_select(0, s).mean(dim=0) for s in spans)
            total_keys += len(spans)
            for t, p in row_entries:
                entries.append((off, len(spans), t, p, span_first))
                q_hs.append(h_row[p])
        if not entries:
            return None, 0, 0
        logits_all = head(torch.stack(q_hs), torch.stack(k_hs))  # (n_ptr, total_keys)
        neg_inf = float("-inf")
        mask = logits_all.new_full(logits_all.shape, neg_inf)
        targets_g = []
        for i, (off, n_spans, t, p, span_first) in enumerate(entries):
            for j in range(n_spans):
                if span_first[j] < p:
                    mask[i, off + j] = 0.0
            targets_g.append(off + t)
        logits = logits_all + mask
        tgt = torch.tensor(targets_g, device=logits.device)
        loss = torch.nn.functional.cross_entropy(logits, tgt)
        n_correct = int((logits.argmax(dim=-1) == tgt).sum().item())
        return loss, len(entries), n_correct

    def _apply_inline_usage_ablation(
        self,
        inputs_embeds: Optional[torch.Tensor],
        input_ids: Optional[torch.Tensor],
        labels: Optional[torch.Tensor],
    ) -> tuple[Optional[torch.Tensor], int]:
        if inputs_embeds is None or input_ids is None:
            return inputs_embeds, 0

        active_spans = self._get_active_inline_anchor_pad_spans(input_ids=input_ids, labels=labels)
        if active_spans is None:
            return inputs_embeds, 0

        mode = str(getattr(self.finetuning_args, "inline_usage_ablation_mode", "zero_sam")).strip().lower()
        ablate_sam = mode in {"zero_sam", "zero_both"}
        ablate_depth = mode in {"zero_depth", "zero_both"}

        target_positions: list[torch.Tensor] = []
        if ablate_sam:
            for sample_spans in active_spans["sam"]:
                target_positions.extend(sample_spans)
        if ablate_depth:
            for sample_spans in active_spans["depth"]:
                target_positions.extend(sample_spans)
        total_positions = sum(int(positions.numel()) for positions in target_positions)
        if total_positions == 0:
            return inputs_embeds, 0

        ablated_embeds = inputs_embeds.clone()
        if ablate_sam:
            for sample_idx, sample_spans in enumerate(active_spans["sam"]):
                for pad_positions in sample_spans:
                    ablated_embeds[sample_idx, pad_positions, :] = 0
        if ablate_depth:
            for sample_idx, sample_spans in enumerate(active_spans["depth"]):
                for pad_positions in sample_spans:
                    ablated_embeds[sample_idx, pad_positions, :] = 0
        return ablated_embeds, total_positions

    def _select_inline_post_anchor_positions(
        self,
        input_ids: Optional[torch.Tensor],
        labels: Optional[torch.Tensor] = None,
    ) -> Optional[torch.Tensor]:
        if input_ids is None or labels is None:
            return None

        token_ids = self._get_anchor_special_token_ids()
        anchor_special_ids = [token_id for token_id in token_ids.values() if token_id is not None]
        if len(anchor_special_ids) == 0:
            return None

        anchor_token_mask = torch.zeros_like(input_ids, dtype=torch.bool)
        for token_id in anchor_special_ids:
            anchor_token_mask |= input_ids.eq(int(token_id))
        if not bool(anchor_token_mask.any().item()):
            return None

        valid_mask = labels.ne(IGNORE_INDEX)
        positions = torch.arange(input_ids.size(1), device=input_ids.device, dtype=torch.long).unsqueeze(0)
        positions = positions.expand_as(input_ids)
        fill_value = torch.full_like(positions, input_ids.size(1))
        first_anchor_pos = torch.where(anchor_token_mask, positions, fill_value).min(dim=1).values
        post_anchor_mask = positions > first_anchor_pos.unsqueeze(1)
        region_mask = valid_mask & post_anchor_mask & (~anchor_token_mask)
        if not bool(region_mask.any().item()):
            return None
        return region_mask

    def _select_inline_behavior_kl_positions(
        self,
        input_ids: Optional[torch.Tensor],
        labels: Optional[torch.Tensor] = None,
    ) -> Optional[torch.Tensor]:
        region = str(getattr(self.finetuning_args, "inline_behavior_kl_region", "post_anchor_assistant")).strip().lower()
        if region != "post_anchor_assistant":
            raise ValueError(f"Unsupported inline behavior-KL region: {region!r}.")
        return self._select_inline_post_anchor_positions(input_ids, labels)

    @staticmethod
    def _compute_masked_ce_loss(
        logits: Optional[torch.Tensor],
        labels: Optional[torch.Tensor],
        mask: Optional[torch.Tensor],
    ) -> Optional[torch.Tensor]:
        if logits is None or labels is None or mask is None:
            return None
        if logits.ndim != 3 or labels.ndim != 2 or mask.ndim != 2:
            return None
        if logits.size(0) != labels.size(0) or logits.size(1) != labels.size(1) or mask.shape != labels.shape:
            return None
        if logits.size(1) <= 1:
            return logits.new_zeros(())

        masked_labels = labels.masked_fill(~mask, IGNORE_INDEX)
        shift_logits = logits[:, :-1, :].contiguous()
        shift_labels = masked_labels[:, 1:].contiguous()
        valid_targets = shift_labels.ne(IGNORE_INDEX)
        if not bool(valid_targets.any().item()):
            return logits.new_zeros(())

        vocab_size = int(shift_logits.size(-1))
        out_of_range_targets = valid_targets & ((shift_labels < 0) | (shift_labels >= vocab_size))
        if bool(out_of_range_targets.any().item()):
            shift_labels = shift_labels.masked_fill(out_of_range_targets, IGNORE_INDEX)
            valid_targets = shift_labels.ne(IGNORE_INDEX)
            if not bool(valid_targets.any().item()):
                return logits.new_zeros(())

        flat_logits = shift_logits.view(-1, shift_logits.size(-1))
        flat_labels = shift_labels.view(-1)
        return torch.nn.functional.cross_entropy(flat_logits, flat_labels, ignore_index=IGNORE_INDEX)

    @staticmethod
    def _compute_masked_kl_loss(
        student_logits: Optional[torch.Tensor],
        teacher_logits: Optional[torch.Tensor],
        mask: Optional[torch.Tensor],
        *,
        temperature: float = 1.0,
    ) -> Optional[torch.Tensor]:
        if student_logits is None or teacher_logits is None or mask is None:
            return None
        if student_logits.ndim != 3 or teacher_logits.ndim != 3 or mask.ndim != 2:
            return None
        if student_logits.shape != teacher_logits.shape:
            return None
        if student_logits.size(0) != mask.size(0) or student_logits.size(1) != mask.size(1):
            return None
        if student_logits.size(1) <= 1:
            return student_logits.new_zeros(())
        if temperature <= 0:
            raise ValueError("`temperature` must be > 0.")

        shift_mask = mask[:, 1:].contiguous()
        if not bool(shift_mask.any().item()):
            return student_logits.new_zeros(())

        shift_student_logits = student_logits[:, :-1, :].contiguous()
        shift_teacher_logits = teacher_logits[:, :-1, :].contiguous()
        flat_mask = shift_mask.view(-1)
        if not bool(flat_mask.any().item()):
            return student_logits.new_zeros(())

        vocab_size = int(shift_student_logits.size(-1))
        selected_student_logits = shift_student_logits.view(-1, vocab_size)[flat_mask] / float(temperature)
        selected_teacher_logits = shift_teacher_logits.view(-1, vocab_size)[flat_mask].detach() / float(temperature)
        teacher_probs = torch.nn.functional.softmax(selected_teacher_logits, dim=-1)
        student_log_probs = torch.nn.functional.log_softmax(selected_student_logits, dim=-1)
        token_kl = torch.nn.functional.kl_div(student_log_probs, teacher_probs, reduction="none").sum(dim=-1)
        if int(token_kl.numel()) == 0:
            return student_logits.new_zeros(())
        return token_kl.mean() * (float(temperature) ** 2)

    @staticmethod
    def _compute_masked_ce_loss_persample(
        logits: Optional[torch.Tensor],
        labels: Optional[torch.Tensor],
        mask: Optional[torch.Tensor],
    ) -> Optional[torch.Tensor]:
        """Per-sequence mean CE over each row's masked answer tokens. Returns Tensor[B] with NaN
        where a row has no valid target. Only the (small) masked positions materialize full-vocab
        work, so this is cheap. Used detached for the per-sample teacher gate."""
        if logits is None or labels is None or mask is None:
            return None
        if logits.ndim != 3 or labels.ndim != 2 or mask.ndim != 2:
            return None
        if logits.size(0) != labels.size(0) or logits.size(1) != labels.size(1) or mask.shape != labels.shape:
            return None
        B = int(logits.size(0))
        if logits.size(1) <= 1:
            return logits.new_full((B,), float("nan"))
        masked_labels = labels.masked_fill(~mask, IGNORE_INDEX)
        shift_logits = logits[:, :-1, :]
        shift_labels = masked_labels[:, 1:]
        valid = shift_labels.ne(IGNORE_INDEX)
        vocab = int(shift_logits.size(-1))
        oor = valid & ((shift_labels < 0) | (shift_labels >= vocab))
        if bool(oor.any().item()):
            shift_labels = shift_labels.masked_fill(oor, IGNORE_INDEX)
            valid = shift_labels.ne(IGNORE_INDEX)
        per = logits.new_full((B,), float("nan"))
        if not bool(valid.any().item()):
            return per
        rows = valid.nonzero(as_tuple=False)[:, 0]
        sel_logits = shift_logits[valid].float()                       # [M, vocab]
        sel_labels = shift_labels[valid].clamp_min(0)                  # [M]
        lse = torch.logsumexp(sel_logits, dim=-1)
        tgt = sel_logits.gather(-1, sel_labels.unsqueeze(-1)).squeeze(-1)
        tok_ce = (lse - tgt)                                          # [M]
        cnt = logits.new_zeros(B).index_add(0, rows, torch.ones_like(tok_ce, dtype=logits.dtype))
        ssum = logits.new_zeros(B).index_add(0, rows, tok_ce.to(logits.dtype))
        got = cnt > 0
        per = torch.where(got, ssum / cnt.clamp_min(1), per)
        return per

    @staticmethod
    def _compute_masked_kl_loss_persample(
        student_logits: Optional[torch.Tensor],
        teacher_logits: Optional[torch.Tensor],
        mask: Optional[torch.Tensor],
        *,
        temperature: float = 1.0,
    ) -> Optional[torch.Tensor]:
        """Per-sequence mean token-KL(teacher||student) over each row's masked positions (teacher
        detached). Returns Tensor[B] (NaN where a row has no masked position). Grad flows to student."""
        if student_logits is None or teacher_logits is None or mask is None:
            return None
        if student_logits.ndim != 3 or teacher_logits.ndim != 3 or mask.ndim != 2:
            return None
        if student_logits.shape != teacher_logits.shape:
            return None
        if student_logits.size(0) != mask.size(0) or student_logits.size(1) != mask.size(1):
            return None
        if temperature <= 0:
            raise ValueError("`temperature` must be > 0.")
        B = int(student_logits.size(0))
        if student_logits.size(1) <= 1:
            return student_logits.new_full((B,), float("nan"))
        shift_mask = mask[:, 1:].contiguous()
        per = student_logits.new_full((B,), float("nan"))
        if not bool(shift_mask.any().item()):
            return per
        rows = shift_mask.nonzero(as_tuple=False)[:, 0]
        ss = (student_logits[:, :-1, :])[shift_mask].float() / float(temperature)       # [M, vocab]
        st = (teacher_logits[:, :-1, :])[shift_mask].detach().float() / float(temperature)
        teacher_probs = torch.nn.functional.softmax(st, dim=-1)
        student_log_probs = torch.nn.functional.log_softmax(ss, dim=-1)
        tok_kl = torch.nn.functional.kl_div(student_log_probs, teacher_probs, reduction="none").sum(dim=-1)
        tok_kl = tok_kl * (float(temperature) ** 2)                                     # [M]
        cnt = student_logits.new_zeros(B).index_add(0, rows, torch.ones_like(tok_kl))
        ssum = student_logits.new_zeros(B).index_add(0, rows, tok_kl)
        got = cnt > 0
        per = torch.where(got, ssum / cnt.clamp_min(1), per)
        return per

    def _probe_dump_ce(self, path, stu_ce_ps, tea_ce_ps, kl_ps, margin):
        """Append per-sample {tag, stu_ce, tea_ce, kl} rows for the CE-probe (env COMT_CE_PROBE)."""
        try:
            import json as _json
            tag = os.environ.get("COMT_CE_PROBE_TAG", "na")
            s = stu_ce_ps.detach().float().cpu().tolist()
            t = tea_ce_ps.detach().float().cpu().tolist()
            k = kl_ps.detach().float().cpu().tolist() if kl_ps is not None else [None] * len(s)
            with open(path, "a") as f:
                for si, ti, ki in zip(s, t, k):
                    f.write(_json.dumps({"tag": tag, "stu_ce": si, "tea_ce": ti, "kl": ki, "margin": margin}) + "\n")
        except Exception:
            pass

    def _compute_inline_teacher_gate(
        self,
        student_metric: Optional[torch.Tensor],
        teacher_metric: Optional[torch.Tensor],
    ) -> tuple[torch.Tensor, bool]:
        reference = student_metric if isinstance(student_metric, torch.Tensor) else teacher_metric
        if not isinstance(reference, torch.Tensor):
            reference = torch.tensor(0.0, dtype=torch.float32)

        gate_metric = str(getattr(self.finetuning_args, "inline_teacher_gate_metric", "masked_ce")).strip().lower()
        gate_level = str(getattr(self.finetuning_args, "inline_teacher_gate_level", "batch")).strip().lower()
        gate_margin = float(getattr(self.finetuning_args, "inline_teacher_gate_margin", 0.0))
        if gate_metric != "masked_ce":
            raise ValueError(f"Unsupported inline teacher gate metric: {gate_metric!r}.")
        if gate_level != "batch":
            raise ValueError(f"Unsupported inline teacher gate level: {gate_level!r}.")

        if student_metric is None or teacher_metric is None:
            return reference.new_zeros(()), False
        if not torch.isfinite(student_metric).item() or not torch.isfinite(teacher_metric).item():
            return reference.new_zeros(()), False

        passed = bool((teacher_metric < (student_metric - gate_margin)).item())
        return reference.new_tensor(1.0 if passed else 0.0), passed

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
        for branch_name in ("sam_branch", "depth_branch"):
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

    def _build_new_token_ids(self):
        """
        返回 shape [K] 的 LongTensor，内容是新增 tokens 的 ids。
        """
        tok = self.processing_class  # tokenizer
        ids = []
        for t in self.model_args.add_tokens:
            tid = tok.convert_tokens_to_ids(t)
            if tid is None or tid == tok.unk_token_id:
                raise ValueError(f"Token {t} not in tokenizer vocab (id={tid}).")
            ids.append(tid)
        # 先放 CPU，真正用的时候再搬到 device
        return torch.tensor(ids, dtype=torch.long)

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
            # v51: global-gist spans (carriers, not text-to-predict — pad interiors CE-masked).
            "gdino_start": self._resolve_special_token_id("<|gdino_start|>"),
            "gdino_end": self._resolve_special_token_id("<|gdino_end|>"),
            "gdino_pad": self._resolve_special_token_id("<|gdino_pad|>"),
            "gdepth_start": self._resolve_special_token_id("<|gdepth_start|>"),
            "gdepth_end": self._resolve_special_token_id("<|gdepth_end|>"),
            "gdepth_pad": self._resolve_special_token_id("<|gdepth_pad|>"),
        }
        # 2026-10-22 g16: every gdino pad id (single <|gdino_pad|> and/or distinct <|gdino_pad_1..N|>) for CE masking.
        cached_ids["gdino_pads"] = tuple(i for i in [cached_ids.get("gdino_pad")]
                                         + [self._resolve_special_token_id(f"<|gdino_pad_{k}|>") for k in range(1, 65)] if i is not None)
        self._anchor_special_token_ids = cached_ids
        return cached_ids

    def _iterative_carrier_stage_groups(self, seq_ids):
        """v65: per-sample list of (pad_positions, carrier_positions) stage groups, ordered by the
        carrier RUN in sequence order. A stage = one contiguous run of <|visual_token|> carriers plus
        the pads it consumes under the SAME 1:1-by-sequence-order mapping the v34 block uses. Returns
        (groups_per_sample, max_stages_local). Only the grounding-channel pads active under the current
        config participate (matches inference pb_run.generate_reinject, which reinjects <|visual_token|>
        carriers only)."""
        anchor_ids = self._get_anchor_special_token_ids()
        carrier_id = self._resolve_special_token_id(VISUAL_TOKEN)
        all_channels = bool(getattr(self.finetuning_args, "carrier_reinject_all_channels", False))
        pad_ids = [anchor_ids.get("sam_pad"), anchor_ids.get("depth_pad"), anchor_ids.get("dino_pad")]
        if all_channels:
            pad_ids += [anchor_ids.get("gdino_pad"), anchor_ids.get("gdepth_pad")]
        pad_ids = [i for i in pad_ids if i is not None]
        groups_per_sample = []
        max_stages = 0
        if carrier_id is None or not pad_ids:
            return [[] for _ in range(int(seq_ids.size(0)))], 0
        for b in range(int(seq_ids.size(0))):
            row = seq_ids[b]
            pad_mask = torch.zeros_like(row, dtype=torch.bool)
            for pid in pad_ids:
                pad_mask |= row == pid
            pad_pos = pad_mask.nonzero(as_tuple=False).flatten()
            car_pos = (row == carrier_id).nonzero(as_tuple=False).flatten()
            n = int(min(pad_pos.numel(), car_pos.numel()))
            if n == 0:
                groups_per_sample.append([])
                continue
            pad_pos = pad_pos[:n]
            car_pos = car_pos[:n]
            # Split the 1:1 pairs into stages at each carrier-run boundary (carrier positions
            # that are not consecutive start a new grounding span's carrier group).
            car_list = car_pos.tolist()
            boundaries = [0]
            for i in range(1, n):
                if car_list[i] != car_list[i - 1] + 1:
                    boundaries.append(i)
            boundaries.append(n)
            groups = []
            for g in range(len(boundaries) - 1):
                s, e = boundaries[g], boundaries[g + 1]
                groups.append((pad_pos[s:e], car_pos[s:e]))
            groups_per_sample.append(groups)
            max_stages = max(max_stages, len(groups))
        return groups_per_sample, max_stages

    def _iterative_reinject_extract(
        self, model, model_inputs, raw_model, model_type,
        removed_position_ids, removed_rope_deltas, output_hidden_states,
    ):
        """v65: rebuild the v54b extractor pass to MATCH inference (pb_run.generate_reinject),
        fixing the Forward-1 train/inference misalignment where every pad hidden was extracted with
        the <|visual_token|> carriers still blank. Because a carrier always follows its own pad, filling
        a carrier never changes that pad's hidden — the fully-filled context is a fixed point, so we can
        (1) bootstrap it with S causal no_grad image-visible forwards (fill carrier group t, then extract
        group t+1 with groups 1..t already filled), then (2) run ONE grad image-visible forward over the
        fully-filled context. That grad forward yields causally-correct, grad-connected pad hiddens AND
        doubles as the v54b TEACHER (Forward-1 ≡ Forward-2 merge). Returns (outputs, ctx_inputs)."""
        seq_ids = model_inputs["input_ids"]
        B, T = int(seq_ids.size(0)), int(seq_ids.size(1))
        base_embeds = raw_model.get_input_embeddings()(seq_ids)
        ctx = base_embeds.detach().clone()

        groups_per_sample, s_local = self._iterative_carrier_stage_groups(seq_ids)
        cap = int(getattr(self.finetuning_args, "iterative_reinject_max_stages", 8))
        # DDP lockstep: every rank must run the SAME number of bootstrap forwards.
        s_tensor = torch.tensor([int(s_local)], device=ctx.device, dtype=torch.long)
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            torch.distributed.all_reduce(s_tensor, op=torch.distributed.ReduceOp.MAX)
        s_global = int(s_tensor.item())
        n_stages = min(s_global, cap)
        # Smoke/observability: prove the multi-span iterative path actually fires (n_stages>1),
        # not just the single-span degenerate case. Logs the first call, the first >1 batch, and
        # every new high-water mark of n_stages (so the cap's real headroom is visible in the log).
        _seen_multi = getattr(self, "_iter_seen_multistage", False)
        _new_max = n_stages > int(getattr(self, "_iter_max_stages_seen", 0))
        self._iter_max_stages_seen = max(int(getattr(self, "_iter_max_stages_seen", 0)), int(n_stages))
        if self.is_world_process_zero() and (not getattr(self, "_iter_stage_logged", False) or (n_stages > 1 and not _seen_multi) or _new_max):
            logger.info_rank0(
                f"[v65 iterative-reinject] step={int(getattr(getattr(self,'state',None),'global_step',0))} "
                f"batch stages: local={int(s_local)} global(all-reduce max)={s_global} run={n_stages} (cap={cap})"
            )
            self._iter_stage_logged = True
            if n_stages > 1:
                self._iter_seen_multistage = True
        if s_global > cap and not getattr(self, "_iter_cap_warned", False) and self.is_world_process_zero():
            logger.info_rank0(
                f"[v65 iterative-reinject] batch max spans {s_global} > cap {cap}: overflow carriers "
                f"filled from the last bootstrap context (bounded approximation)."
            )
            self._iter_cap_warned = True

        def _visible_embed_inputs(embeds):
            inp = dict(model_inputs)
            inp.pop("input_ids", None)
            inp["inputs_embeds"] = embeds
            if removed_position_ids is not None:
                inp["position_ids"] = self._make_tensor_contiguous(removed_position_ids, force_clone=True)
            if removed_rope_deltas is not None:
                inp["rope_deltas"] = self._make_tensor_contiguous(removed_rope_deltas, force_clone=True)
            if model_type in {"qwen3_vl", "qwen3_vl_moe", "qwen2_5_vl"}:
                if inp.get("position_ids") is None:
                    raise ValueError("v65 iterative-reinject with Qwen3-VL requires `position_ids`.")
                inp = self._normalize_qwen_vl_inputs(inp)
            return inp

        def _fill_stage(h, stage_idx, is_last):
            for b in range(B):
                groups = groups_per_sample[b]
                if stage_idx < len(groups):
                    pad_p, car_p = groups[stage_idx]
                    ctx[b, car_p] = h[b, pad_p].to(ctx.dtype)
                if is_last and len(groups) > stage_idx + 1:
                    # capped overflow: fill every remaining group from this last context.
                    for gp, gc in groups[stage_idx + 1:]:
                        ctx[b, gc] = h[b, gp].to(ctx.dtype)

        # (1) Bootstrap the fully-filled carrier context — no_grad, image-visible, causal order.
        # Use raw_model (unwrapped) so these throwaway passes never touch the DDP reducer/buckets.
        was_training = raw_model.training
        raw_model.eval()
        try:
            with torch.no_grad():
                for t in range(n_stages):
                    boot_out = raw_model(**_visible_embed_inputs(ctx), output_hidden_states=True)
                    _fill_stage(boot_out.hidden_states[-1], t, is_last=(t == n_stages - 1))
                    del boot_out
        finally:
            if was_training:
                raw_model.train()

        # (2) One grad image-visible forward over the fixed-point context = extractor + v54b teacher.
        # This one goes through the DDP-wrapped `model` so its gradients are synchronized.
        ctx_inputs = _visible_embed_inputs(ctx)
        outputs = model(**ctx_inputs, output_hidden_states=output_hidden_states)
        return outputs, ctx_inputs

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
        # v73: 50%-sample gating — a random Bernoulli(prob) subset gets the bottleneck; the rest get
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
                        if isinstance(pad_id, (tuple, list)) else (span_input_ids == pad_id))   # 2026-10-22 g16: pad-id set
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
        # 2026-10-22 g16m: the per-object <|depth_*|> span is retired (0 occurrences in the data; the tokens are no longer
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

        # BUGFIX: the <|visual_token|> carriers are appended AFTER <*_end>, i.e. OUTSIDE the
        # [start..end] span masked above, so they kept CE loss — the model wrongly learned to
        # EMIT them autoregressively (they appear in plain greedy output). They are injected
        # feature-carriers, NOT text to predict; mask them from CE entirely so the only signal
        # on those positions is the answer attending to their injected features.
        vt_id = self._resolve_special_token_id(VISUAL_TOKEN)
        if vt_id is not None:
            masked_labels[input_ids == vt_id] = IGNORE_INDEX

        # v49p: <point_pad> carriers are injected feature-holders, NOT text to predict — mask
        # them from CE like <|visual_token|>. The <point> opener KEEPS CE (real reasoning token
        # the model must emit autoregressively; also the pointer-head query position).
        if bool(getattr(self.finetuning_args, "enable_point_reinjection", False)):
            ppad_id = self._resolve_special_token_id(
                str(getattr(self.finetuning_args, "point_pad_token", "<point_pad>"))
            )
            if ppad_id is not None:
                masked_labels[input_ids == ppad_id] = IGNORE_INDEX

        # v71: <point_end> closes the <point> feature carrier. It is force-injected after <point>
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

    def _get_placeholder_text_patterns(self) -> list:
        """Token-id patterns for literal dataset placeholder STRINGS ('<segmentation>', '<depth>').

        These are plain BPE text (NOT special tokens); in pure runs they otherwise become junk CE
        targets. Encode bare + space-prefixed variants (BPE differs by left context)."""
        cached = getattr(self, "_placeholder_text_patterns", None)
        if cached is not None:
            return cached
        tokenizer = getattr(self, "processing_class", None)
        encode = getattr(tokenizer, "encode", None)
        patterns = []
        if callable(encode):
            seen = set()
            for phrase in ("<segmentation>", "<depth>"):
                for variant in (phrase, " " + phrase, "\n" + phrase):
                    try:
                        ids = tuple(encode(variant, add_special_tokens=False))
                    except Exception:
                        continue
                    if ids and ids not in seen:
                        seen.add(ids)
                        patterns.append(torch.tensor(ids, dtype=torch.long))
        self._placeholder_text_patterns = patterns
        if patterns:
            logger.info_rank0(
                f"CoMT: masking CE on placeholder text; {len(patterns)} token patterns "
                f"(lens: {[p.numel() for p in patterns]})."
            )
        return patterns

    def _maybe_mask_placeholder_text_ce(
        self, input_ids: Optional[torch.Tensor], labels: Optional[torch.Tensor]
    ) -> Optional[torch.Tensor]:
        """Set labels=IGNORE_INDEX on occurrences of placeholder text patterns (runtime, per batch)."""
        if labels is None or input_ids is None:
            return labels
        if not bool(getattr(self.finetuning_args, "mask_placeholder_text_ce", False)):
            return labels
        patterns = self._get_placeholder_text_patterns()
        if not patterns:
            return labels
        masked = labels.clone()
        seq_len = input_ids.size(1)
        n_masked = 0
        for pat in patterns:
            pat = pat.to(input_ids.device)
            L = pat.numel()
            if L == 0 or L > seq_len:
                continue
            windows = input_ids.unfold(1, L, 1)  # [B, seq_len-L+1, L]
            hits = (windows == pat).all(dim=2)  # [B, seq_len-L+1]
            if not hits.any():
                continue
            for b_idx, s_idx in zip(*hits.nonzero(as_tuple=True)):
                masked[b_idx, s_idx : s_idx + L] = IGNORE_INDEX
                n_masked += L
        if n_masked and not getattr(self, "_placeholder_mask_logged", False):
            self._placeholder_mask_logged = True
            logger.info_rank0(f"CoMT: placeholder-text CE mask ACTIVE (first batch masked {n_masked} tokens).")
        return masked

    @staticmethod
    def _mask_grad_rows_(W: torch.Tensor, keep_ids: torch.Tensor):
        """
        原地把 W.grad 除 keep_ids 行之外全部清零。
        W: embedding / lm_head weight
        keep_ids: [K] long tensor on same device
        """
        if W is None or W.grad is None:
            return
        grad = W.grad
        # grad: [vocab, dim]
        mask = torch.zeros(grad.size(0), device=grad.device, dtype=torch.bool)
        mask[keep_ids] = True
        grad.mul_(mask.unsqueeze(1))

    def _apply_new_token_grad_mask_(self, model: torch.nn.Module):
        """
        只更新新增 token 对应的 embedding/lm_head 行，并对这些行的梯度做放大（等效更高 lr）。
        兼容 DDP / Deepspeed：先 unwrap 得到底层模型。
        """
        if not self._only_update_new_token_rows:
            return
        if self._new_token_ids is None:
            return

        # ===== 关键：unwrap DDP / DeepSpeed =====
        raw_model = model
        if hasattr(raw_model, "module"):  # DDP
            raw_model = raw_model.module
        # accelerate 提供的 unwrap（更通用），如果可用优先
        if hasattr(self, "accelerator") and self.accelerator is not None:
            try:
                raw_model = self.accelerator.unwrap_model(model)
            except Exception:
                pass

        device = next(raw_model.parameters()).device
        keep_ids = self._new_token_ids.to(device)

        grad_scale = float(getattr(self.finetuning_args, "new_token_grad_scale", 1.0))

        def _mask_and_scale_(W: torch.Tensor):
            if W is None or W.grad is None:
                return
            g = W.grad
            mask = torch.zeros(g.size(0), device=g.device, dtype=torch.bool)
            mask[keep_ids] = True
            g.mul_(mask.unsqueeze(1))
            if grad_scale != 1.0:
                g[keep_ids] *= grad_scale

        # input embeddings
        in_emb = raw_model.get_input_embeddings()
        if in_emb is not None and hasattr(in_emb, "weight"):
            _mask_and_scale_(in_emb.weight)

        # output embeddings (lm_head)
        out_emb = raw_model.get_output_embeddings()
        if out_emb is not None and hasattr(out_emb, "weight"):
            _mask_and_scale_(out_emb.weight)


    @override
    def _grounding_aux_loss(self, anchor_out: dict, ref: torch.Tensor) -> torch.Tensor:
        """Sum of the grounding auxiliary losses (SAM/DINO/depth/gist/pointer/quantizer/distill).

        This MIRRORS the grounding subset of compute_loss (trainer.py ~3024-3053), i.e. everything
        in the SFT `loss` line EXCEPT `text_ce_loss` and the SFT-only inline-behavior KL term.
        It is used by the RL step so the exact same grounding objectives fire every RL update.
        NB: keep in sync with compute_loss if the SFT aggregation changes.
        `ref` is any live tensor on the right device/dtype (for zero fallbacks).
        """
        fa = self.finetuning_args
        z = ref.new_zeros(())
        anchor_loss_weight = float(getattr(fa, "anchor_loss_weight", 0.0))
        anchor_sam_weight = float(getattr(fa, "anchor_sam_weight", 1.0))
        anchor_depth_weight = float(getattr(fa, "anchor_depth_weight", 1.0))
        combined_anchor = anchor_loss_weight * (
            anchor_sam_weight * anchor_out.get("sam_alignment_loss", z)
            + anchor_depth_weight * anchor_out.get("depth_alignment_loss", z)
        )
        combined_object_depth = float(getattr(fa, "object_depth_weight", 0.0)) * anchor_out.get("object_depth_loss", z)
        combined_dino = float(getattr(fa, "anchor_dino_weight", 0.0)) * anchor_out.get("dino_loss", z)
        combined_gist = (
            float(getattr(fa, "anchor_gist_dino_weight", 0.0)) * anchor_out.get("gist_dino_loss", z)
            + float(getattr(fa, "anchor_gist_depth_weight", 0.0)) * anchor_out.get("gist_depth_loss", z)
        )
        combined_quantizer = (
            float(getattr(fa, "sam_quantizer_loss_weight", 0.0)) * anchor_out.get("sam_quantizer_loss", z)
            + float(getattr(fa, "depth_quantizer_loss_weight", 0.0)) * anchor_out.get("depth_quantizer_loss", z)
        )
        raw_distill = anchor_out.get("sam_prompt_distill_loss", z)
        scaled_distill = torch.log1p(raw_distill) if bool(getattr(fa, "sam_prompt_distill_log_scale", False)) else raw_distill
        combined_distill = float(getattr(fa, "sam_prompt_distill_loss_weight", 0.0)) * scaled_distill
        pointer = float(getattr(fa, "pointer_loss_weight", 0.1)) * anchor_out.get("pointer_ref_loss", z)
        return (
            combined_anchor + combined_object_depth + combined_dino + combined_gist
            + combined_quantizer + combined_distill + pointer
        )

    def training_step(self, model: torch.nn.Module, inputs: dict, *args, **kwargs) -> torch.Tensor:
        # v0-rl-v80: RL stage is a fully separate branch; the SFT path below is untouched.
        if bool(getattr(self.finetuning_args, "rl_enable", False)):
            from .rl import rl_training_step
            return rl_training_step(self, model, inputs)

        model.train()
        if self.anchor_supervisor is not None:
            self.anchor_supervisor.train()

        inputs = self._prepare_inputs(inputs)

        with self.compute_loss_context_manager():
            loss = self.compute_loss(model, inputs)

        # 2026-10-22: DeepSpeed ZeRO reduces gradients per parameter in backward-hook order and has no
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
        self._apply_new_token_grad_mask_(model)

        # HuggingFace clips model.parameters() externally, but anchor_supervisor lives in a
        # separate param_group and is never included in that clip. With non-residual VQ the
        # depth pre_proj/codebook grads can explode to 50k+, corrupting shared LLM layers and
        # preventing SAM from learning. Clip here after every backward to keep them bounded.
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
                _alr = float(os.environ.get("COMT_ANCHOR_LR", self.args.learning_rate))   # 2026-10-22: heads may use their own lr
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
        run_inline_teacher_rerun = self._inline_teacher_rerun_requested()
        run_inline_usage_ablation = self._should_run_inline_usage_ablation()
        run_visual_reinjection = bool(
            self._visual_token_block_requested()
            and self.anchor_supervisor is not None
            and self.finetuning_args.enable_anchor_tokens
        )
        run_sam_backproj = bool(
            self.anchor_supervisor is not None
            and getattr(self.finetuning_args, "enable_sam_backproj", False)
            and getattr(self.finetuning_args, "enable_anchor_tokens", False)
        )
        run_depth_backproj = bool(
            self.anchor_supervisor is not None
            and getattr(self.finetuning_args, "enable_depth_backproj", False)
            and getattr(self.finetuning_args, "enable_anchor_tokens", False)
        )
        run_any_backproj = run_sam_backproj or run_depth_backproj
        run_v34_direct_inject = bool(
            getattr(self.finetuning_args, "v34_direct_hidden_inject", False)
            and getattr(self.finetuning_args, "enable_anchor_tokens", False)
        )
        run_anchor_supervision = bool(
            self.anchor_supervisor is not None
            and self.finetuning_args.enable_anchor_tokens
            and (
                float(getattr(self.finetuning_args, "anchor_loss_weight", 0.0)) > 0.0
                or float(getattr(self.finetuning_args, "anchor_sam_weight", 1.0)) > 0.0
                or float(getattr(self.finetuning_args, "anchor_depth_weight", 1.0)) > 0.0
                or float(getattr(self.finetuning_args, "sam_quantizer_loss_weight", 0.0)) > 0.0
                or float(getattr(self.finetuning_args, "sam_prompt_distill_loss_weight", 0.0)) > 0.0
                or float(getattr(self.finetuning_args, "depth_quantizer_loss_weight", 0.0)) > 0.0
                or run_inline_teacher_rerun
                or run_inline_usage_ablation
                or run_visual_reinjection
                or run_any_backproj
            )
        )

        model_inputs = dict(inputs)
        removed_position_ids = None
        removed_rope_deltas = None
        if "labels" in model_inputs:
            model_inputs["labels"] = self._maybe_mask_anchor_ce_labels(
                model_inputs.get("input_ids"), model_inputs.get("labels")
            )
            model_inputs["labels"] = self._maybe_mask_placeholder_text_ce(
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
            _bm = self._build_bottleneck_mask(model_inputs["input_ids"], dtype=next(model.parameters()).dtype)  # 2026-10-22: SDPA needs the additive mask in the query dtype (DeepSpeed bf16 has no autocast to hide an fp32 mask)
            if _bm is not None:
                model_inputs["attention_mask"] = _bm
                if not getattr(self, "_bneck_logged", False):
                    _bid = self._bottleneck_token_ids()
                    logger.info_rank0(f"[bottleneck] HARD mask ON: image={_bid['image']} gist={_bid['gist']} glimpse={_bid['glimpse']}")
                    self._bneck_logged = True

        # v65 iterative-reinject: replace the plain all-raw-carrier extractor forward with a bootstrapped
        # fully-filled-carrier context that mirrors inference (see _iterative_reinject_extract). The grad
        # forward it returns doubles as the v54b teacher (Forward-1 ≡ Forward-2 merge).
        _iter_active = bool(
            getattr(self.finetuning_args, "enable_iterative_reinject", False)
            and getattr(self.finetuning_args, "v54b_three_forward", False)
            and run_v34_direct_inject
        )
        _iter_ctx_inputs = None
        _out_hidden = (
            run_anchor_supervision
            or run_inline_teacher_rerun
            or run_visual_reinjection
            or run_v34_direct_inject
        )
        try:
            if _iter_active:
                outputs, _iter_ctx_inputs = self._iterative_reinject_extract(
                    model, model_inputs, raw_model, model_type,
                    removed_position_ids, removed_rope_deltas, output_hidden_states=True,
                )
                if not getattr(self, "_iter_reinject_logged", False) and self.is_world_process_zero():
                    logger.info_rank0(
                        "[v65 iterative-reinject] ACTIVE: bootstrapped fully-filled carrier context + "
                        "merged extractor/teacher forward (Forward-1 ≡ Forward-2)."
                    )
                    self._iter_reinject_logged = True
            else:
                outputs = model(
                    **model_inputs,
                    output_hidden_states=_out_hidden,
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

        # ===== EXP 1: gdino positional-plumbing probe (one-shot, env COMT_V80_POSPROBE) =====
        if os.environ.get("COMT_V80_POSPROBE") and not getattr(self, "_v80_posprobe_done", False):
            try:
                import torch as _t
                self._v80_posprobe_done = True
                tok = getattr(self, "processing_class", None)
                tok = getattr(tok, "tokenizer", tok)
                def _tid(s):
                    try: return int(tok.convert_tokens_to_ids(s))
                    except Exception: return None
                gs, ge = _tid("<|gdino_start|>"), _tid("<|gdino_end|>")
                ids = model_inputs["input_ids"][0]
                seq = ids.tolist()
                si = seq.index(gs) if gs in seq else -1
                ei = next((k for k in range(si + 1, len(seq)) if seq[k] == ge), -1) if si >= 0 else -1
                print(f"[posprobe] gdino_start_id={gs} gdino_end_id={ge} span=({si},{ei})", flush=True)
                if si >= 0 and ei > si:
                    pos4 = list(range(si + 1, si + 5))
                    print(f"[posprobe] gdino 4 carrier seq-indices={pos4}", flush=True)
                    print(f"[posprobe] token_ids at carriers={[seq[p] for p in pos4]} "
                          f"(start={seq[si]}, end={seq[ei]})", flush=True)
                    # position_ids via the model's OWN rope index (what RoPE actually consumes).
                    # Walk the wrapped module tree (PEFT/base) to find get_rope_index.
                    gri = None
                    _cur = raw_model
                    for _ in range(6):
                        if hasattr(_cur, "get_rope_index"):
                            gri = _cur.get_rope_index; break
                        _cur = getattr(_cur, "model", None) or getattr(_cur, "base_model", None)
                        if _cur is None: break
                    if gri is not None:
                        try:
                            pid, _ = gri(model_inputs["input_ids"], model_inputs.get("image_grid_thw"),
                                         model_inputs.get("video_grid_thw"), model_inputs.get("attention_mask"))
                            # pid: [3, B, seq] (mrope: temporal,h,w)
                            for d, nm in enumerate(["t", "h", "w"]):
                                vals = [int(pid[d, 0, p]) for p in pos4]
                                mono = all(vals[k + 1] > vals[k] for k in range(3))
                                print(f"[posprobe] position_ids[{nm}] at carriers={vals} monotonic_incr={mono}", flush=True)
                        except Exception as _e:
                            print(f"[posprobe] get_rope_index failed: {type(_e).__name__} {str(_e)[:100]}", flush=True)
                    # per-layer pairwise hidden cosine + centered residual + SVD effective rank
                    hs = getattr(outputs, "hidden_states", None)
                    if hs is not None:
                        nL = len(hs)
                        sel = sorted(set([0, nL // 4, nL // 2, 3 * nL // 4, nL - 1]))
                        for li in sel:
                            H = hs[li][0].index_select(0, _t.tensor(pos4, device=hs[li].device)).float()  # [4,D]
                            Hn = H / (H.norm(dim=1, keepdim=True) + 1e-6)
                            C = Hn @ Hn.t(); raw = C[~_t.eye(4, dtype=_t.bool, device=C.device)].mean()
                            hbar = H.mean(0, keepdim=True); Hc = H - hbar
                            Rn = Hc / (Hc.norm(dim=1, keepdim=True) + 1e-6)
                            Cr = Rn @ Rn.t(); rescos = Cr[~_t.eye(4, dtype=_t.bool, device=Cr.device)].mean()
                            sv = _t.linalg.svdvals(Hc)                      # [4] singular values of centered matrix
                            e = (sv ** 2) / (sv ** 2).sum().clamp_min(1e-9)
                            eff_rank = float(_t.exp(-(e * (e + 1e-12).log()).sum()))  # participation ratio (exp entropy)
                            rmag = float((Hc.norm(dim=1).mean()) / (hbar.norm() + 1e-6))
                            print(f"[posprobe] layer {li:2d}/{nL-1}: rawcos={float(raw):.4f} rescos={float(rescos):.4f} "
                                  f"eff_rank={eff_rank:.3f} svals={[round(float(x),1) for x in sv]} residmag/sharedmag={rmag:.4f}", flush=True)
                    else:
                        print("[posprobe] outputs.hidden_states is None (set output_hidden_states)", flush=True)
            except Exception as _e:
                print(f"[posprobe] ERROR {type(_e).__name__}: {str(_e)[:160]}", flush=True)
        # ===== end EXP 1 probe =====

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

        _gp_mu, _gp_lambda = self._ground_pressure_weights()
        if bool(getattr(self.finetuning_args, "enable_ground_pressure", False)) and self.is_world_process_zero():
            _gp_step = int(getattr(getattr(self, "state", None), "global_step", 0))
            if _gp_step % 20 == 0:
                logger.info_rank0(f"[ground_pressure] step={_gp_step} mu(image_CE)={_gp_mu:.3f} lambda(inject_CE)={_gp_lambda:.3f}")
        _v54b = bool(getattr(self.finetuning_args, "v54b_three_forward", False))
        # v70 ablation (env COMT_V70_NO_REINJECT=1): NO re-injection, NO carriers. Two forwards only —
        # Forward-2 = image-visible (this `outputs`: grounding/visual-token losses + answer CE + KL teacher,
        # requires v54b_three_forward=false so `_kl_teacher_out = outputs`); Forward-3 = image-BLIND student
        # built by the v34 block but with the carrier/gist/point injection SKIPPED (pure text) + KL to F2.
        _v70_blind = bool(os.environ.get("COMT_V70_NO_REINJECT"))
        if _v54b:
            # v54b THREE-FORWARD: Forward-1 (`outputs`) is the EXTRACTOR only — it produces the pad
            # hidden states (for carrier filling) and the grounding losses. Its answer CE is dropped;
            # the mu-weighted answer CE moves to the image-visible TEACHER (Forward-2) built in the
            # v34 block. Zero-connected placeholder keeps text_ce_loss a live tensor for DDP parity.
            text_ce_loss = 0.0 * _compute_weighted_text_ce_loss(outputs, model_inputs)
        else:
            text_ce_loss = _gp_mu * _compute_weighted_text_ce_loss(outputs, model_inputs)

        anchor_out = {
            "sam_bce_loss": text_ce_loss.new_zeros(()),
            "sam_dice_loss": text_ce_loss.new_zeros(()),
            "sam_alignment_loss": text_ce_loss.new_zeros(()),
            "sam_quantizer_loss": text_ce_loss.new_zeros(()),
            "sam_prompt_distill_loss": text_ce_loss.new_zeros(()),
            "depth_alignment_loss": text_ce_loss.new_zeros(()),
            "depth_quantizer_loss": text_ce_loss.new_zeros(()),
            "sam_active": text_ce_loss.new_zeros(()),
            "depth_active": text_ce_loss.new_zeros(()),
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
        if run_anchor_supervision or run_inline_teacher_rerun or run_visual_reinjection:
            if getattr(self.finetuning_args, "finetuning_type", None) == "lora":
                anchor_out = self.anchor_supervisor(
                    input_ids=inputs["input_ids"],
                    hidden_states=outputs.hidden_states[-1],
                    labels=inputs.get("labels"),
                    images=inputs.get("images"),
                    sam3_segment_prompts=inputs.get("sam3_segment_prompts"),
                    sam3_precomputed_masks_file=inputs.get("sam3_precomputed_masks_file"),
                    export_visual_thoughts=(run_inline_teacher_rerun or run_visual_reinjection),
                    export_back_projections=run_any_backproj,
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
                        export_visual_thoughts=(run_inline_teacher_rerun or run_visual_reinjection),
                        export_back_projections=run_any_backproj,
                        **_ptr_kwargs,
                    )

        inline_student_region_ce = None
        inline_teacher_region_ce = None
        inline_behavior_kl_loss = None
        inline_teacher_gate = None
        inline_usage_student_region_ce = None
        inline_usage_ablated_region_ce = None
        inline_usage_delta_ce = None
        inline_behavior_kl_weight = float(getattr(self.finetuning_args, "inline_behavior_kl_weight", 0.0))
        rerun_embed_dtype = outputs.hidden_states[-1].dtype if getattr(outputs, "hidden_states", None) else None
        inline_region_mask = None
        if run_inline_teacher_rerun:
            with torch.inference_mode():
                base_inputs_embeds = raw_model.get_input_embeddings()(model_inputs["input_ids"])
                if rerun_embed_dtype is not None and base_inputs_embeds.dtype != rerun_embed_dtype:
                    base_inputs_embeds = base_inputs_embeds.to(dtype=rerun_embed_dtype)
                teacher_inline_inputs_embeds = self._replace_inline_anchor_embeddings(
                    base_inputs_embeds,
                    model_inputs["input_ids"],
                    model_inputs.get("labels"),
                    anchor_out,
                )
            teacher_inputs = dict(model_inputs)
            teacher_inputs.pop("input_ids", None)
            teacher_inputs["inputs_embeds"] = teacher_inline_inputs_embeds
            if removed_position_ids is not None:
                teacher_inputs["position_ids"] = self._make_tensor_contiguous(removed_position_ids, force_clone=True)
            if removed_rope_deltas is not None:
                teacher_inputs["rope_deltas"] = self._make_tensor_contiguous(removed_rope_deltas, force_clone=True)
            if model_type in {"qwen3_vl", "qwen3_vl_moe", "qwen2_5_vl"}:
                if teacher_inputs.get("position_ids") is None:
                    raise ValueError(
                        "v14 inline teacher rerun with Qwen3-VL requires `position_ids` for the second pass because "
                        "`inputs_embeds` replaces `input_ids`."
                    )
                teacher_inputs = self._normalize_qwen_vl_inputs(teacher_inputs)

            try:
                with torch.inference_mode():
                    teacher_outputs = model(**teacher_inputs, output_hidden_states=False)
            except Exception as error:
                self._log_model_forward_failure(
                    raw_model,
                    teacher_inputs,
                    error,
                    extra_tensors={
                        "inline_teacher_inputs_embeds": teacher_inline_inputs_embeds,
                    },
                )
                raise

            inline_region_mask = self._select_inline_behavior_kl_positions(
                model_inputs.get("input_ids"),
                model_inputs.get("labels"),
            )
            inline_student_region_ce = self._compute_masked_ce_loss(
                getattr(outputs, "logits", None),
                model_inputs.get("labels"),
                inline_region_mask,
            )
            inline_teacher_region_ce = self._compute_masked_ce_loss(
                getattr(teacher_outputs, "logits", None),
                teacher_inputs.get("labels"),
                inline_region_mask,
            )
            inline_teacher_gate, teacher_gate_passed = self._compute_inline_teacher_gate(
                inline_student_region_ce,
                inline_teacher_region_ce,
            )
            if teacher_gate_passed and inline_behavior_kl_weight > 0.0:
                inline_behavior_kl_loss = self._compute_masked_kl_loss(
                    getattr(outputs, "logits", None),
                    getattr(teacher_outputs, "logits", None),
                    inline_region_mask,
                    temperature=float(getattr(self.finetuning_args, "inline_behavior_kl_temperature", 1.0)),
                )

        if run_inline_usage_ablation:
            if inline_region_mask is None:
                inline_region_mask = self._select_inline_behavior_kl_positions(
                    model_inputs.get("input_ids"),
                    model_inputs.get("labels"),
                )
            inline_usage_student_region_ce = self._compute_masked_ce_loss(
                getattr(outputs, "logits", None),
                model_inputs.get("labels"),
                inline_region_mask,
            )
            with torch.inference_mode():
                base_inputs_embeds = raw_model.get_input_embeddings()(model_inputs["input_ids"])
                if rerun_embed_dtype is not None and base_inputs_embeds.dtype != rerun_embed_dtype:
                    base_inputs_embeds = base_inputs_embeds.to(dtype=rerun_embed_dtype)
                ablated_inputs_embeds, ablated_position_count = self._apply_inline_usage_ablation(
                    base_inputs_embeds,
                    model_inputs.get("input_ids"),
                    model_inputs.get("labels"),
                )
                if ablated_position_count > 0:
                    ablated_inputs = dict(model_inputs)
                    ablated_inputs.pop("input_ids", None)
                    ablated_inputs["inputs_embeds"] = ablated_inputs_embeds
                    if removed_position_ids is not None:
                        ablated_inputs["position_ids"] = self._make_tensor_contiguous(
                            removed_position_ids, force_clone=True
                        )
                    if removed_rope_deltas is not None:
                        ablated_inputs["rope_deltas"] = self._make_tensor_contiguous(
                            removed_rope_deltas, force_clone=True
                        )
                    if model_type in {"qwen3_vl", "qwen3_vl_moe", "qwen2_5_vl"}:
                        if ablated_inputs.get("position_ids") is None:
                            raise ValueError(
                                "Inline usage ablation with Qwen3-VL requires `position_ids` because "
                                "`inputs_embeds` replaces `input_ids`."
                            )
                        ablated_inputs = self._normalize_qwen_vl_inputs(ablated_inputs)

                    try:
                        ablated_outputs = model(**ablated_inputs, output_hidden_states=False)
                    except Exception as error:
                        self._log_model_forward_failure(
                            raw_model,
                            ablated_inputs,
                            error,
                            extra_tensors={
                                "inline_usage_ablated_inputs_embeds": ablated_inputs_embeds,
                            },
                        )
                        raise
                    inline_usage_ablated_region_ce = self._compute_masked_ce_loss(
                        getattr(ablated_outputs, "logits", None),
                        ablated_inputs.get("labels"),
                        inline_region_mask,
                    )
                    if inline_usage_student_region_ce is not None and inline_usage_ablated_region_ce is not None:
                        inline_usage_delta_ce = inline_usage_ablated_region_ce - inline_usage_student_region_ce

        if run_visual_reinjection:
            visual_tokens = self._build_visual_token_block(anchor_out=anchor_out)
            if visual_tokens is None:
                raise ValueError("Visual token reinjection was enabled but no visual token block could be built.")

            with torch.inference_mode():
                base_inputs_embeds = raw_model.get_input_embeddings()(model_inputs["input_ids"])
                if rerun_embed_dtype is not None and base_inputs_embeds.dtype != rerun_embed_dtype:
                    base_inputs_embeds = base_inputs_embeds.to(dtype=rerun_embed_dtype)
                reinjected_inputs_embeds = self._replace_visual_placeholder_embeddings(
                    base_inputs_embeds,
                    model_inputs["input_ids"],
                    visual_tokens,
                )
            reinjected_inputs = dict(model_inputs)
            reinjected_inputs.pop("input_ids", None)
            reinjected_inputs["inputs_embeds"] = reinjected_inputs_embeds
            if removed_position_ids is not None:
                reinjected_inputs["position_ids"] = self._make_tensor_contiguous(removed_position_ids, force_clone=True)
            if removed_rope_deltas is not None:
                reinjected_inputs["rope_deltas"] = self._make_tensor_contiguous(removed_rope_deltas, force_clone=True)
            if model_type in {"qwen3_vl", "qwen3_vl_moe", "qwen2_5_vl"}:
                if reinjected_inputs.get("position_ids") is None:
                    raise ValueError(
                        "v14A reinjection with Qwen3-VL requires `position_ids` for the second pass because "
                        "`inputs_embeds` replaces `input_ids`."
                    )
                reinjected_inputs = self._normalize_qwen_vl_inputs(reinjected_inputs)

            try:
                reinjected_outputs = model(**reinjected_inputs, output_hidden_states=False)
            except Exception as error:
                self._log_model_forward_failure(
                    raw_model,
                    reinjected_inputs,
                    error,
                    extra_tensors={
                        "visual_tokens": visual_tokens,
                    },
                )
                raise
            text_ce_loss = _compute_weighted_text_ce_loss(reinjected_outputs, reinjected_inputs)
            outputs = reinjected_outputs

        sam_backproj_ce = text_ce_loss.new_zeros(())
        depth_backproj_ce = text_ce_loss.new_zeros(())
        if run_any_backproj:
            sam_back_projections = anchor_out.get("sam_back_projections") if run_sam_backproj else None
            depth_back_projections = anchor_out.get("depth_back_projections") if run_depth_backproj else None
            has_sam_backproj = sam_back_projections is not None and any(len(s) > 0 for s in sam_back_projections)
            has_depth_backproj = depth_back_projections is not None and any(len(s) > 0 for s in depth_back_projections)
            has_any_backproj = has_sam_backproj or has_depth_backproj

            # Always build the second-pass inputs regardless of has_any_backproj.
            # Both DDP workers must execute the same number of forward/backward passes;
            # if only the worker with anchor tokens runs the second pass, the DDP reducer's
            # find_unused_parameters AllReduce will deadlock waiting for the other worker.
            with torch.no_grad():
                base_inputs_embeds = raw_model.get_input_embeddings()(model_inputs["input_ids"])
                if rerun_embed_dtype is not None and base_inputs_embeds.dtype != rerun_embed_dtype:
                    base_inputs_embeds = base_inputs_embeds.to(dtype=rerun_embed_dtype)

            backproj_inputs = dict(model_inputs)
            backproj_inputs.pop("input_ids", None)
            # Remove raw visual inputs: inputs_embeds already has visual features merged from
            # the first pass. Keeping pixel_values would cause Qwen3-VL to re-encode images
            # and call get_placeholder_mask(input_ids=None, ...) which uses embedding comparison
            # — vulnerable to phantom dcode token rows that are bit-for-bit equal to image_pad.
            for _vk in ("pixel_values", "pixel_values_videos", "image_grid_thw", "video_grid_thw"):
                backproj_inputs.pop(_vk, None)

            if has_any_backproj:
                B, T, H = base_inputs_embeds.shape
                flat_base = base_inputs_embeds.detach().view(-1, H)

                # Collect all (flat_position, embedding) pairs from both SAM and depth branches.
                all_flat_indices: list[torch.Tensor] = []
                all_back_embeds: list[torch.Tensor] = []

                if has_sam_backproj:
                    for sample_idx, sample_spans in enumerate(sam_back_projections):
                        for pad_positions, back_proj in sample_spans:
                            flat_idx = pad_positions.to(device=flat_base.device) + sample_idx * T
                            all_flat_indices.append(flat_idx)
                            all_back_embeds.append(
                                back_proj.expand(int(pad_positions.numel()), -1).to(
                                    device=flat_base.device, dtype=flat_base.dtype
                                )
                            )

                if has_depth_backproj:
                    for sample_idx, sample_groups in enumerate(depth_back_projections):
                        for pad_positions, back_proj in sample_groups:
                            flat_idx = pad_positions.to(device=flat_base.device) + sample_idx * T
                            all_flat_indices.append(flat_idx)
                            all_back_embeds.append(
                                back_proj.expand(int(pad_positions.numel()), -1).to(
                                    device=flat_base.device, dtype=flat_base.dtype
                                )
                            )

                all_flat_idx_t = torch.cat(all_flat_indices, dim=0)
                all_back_embeds_t = torch.cat(all_back_embeds, dim=0)

                # index_put (non-in-place) creates a new tensor; gradient flows through back embeds.
                flat_result = flat_base.index_put((all_flat_idx_t,), all_back_embeds_t, accumulate=False)
                backproj_inputs["inputs_embeds"] = flat_result.view(B, T, H)
            else:
                # No backproj positions this batch: use original embeddings (detached).
                backproj_inputs["inputs_embeds"] = base_inputs_embeds.detach()

            if removed_position_ids is not None:
                backproj_inputs["position_ids"] = self._make_tensor_contiguous(
                    removed_position_ids, force_clone=True
                )
            if removed_rope_deltas is not None:
                backproj_inputs["rope_deltas"] = self._make_tensor_contiguous(
                    removed_rope_deltas, force_clone=True
                )
            if model_type in {"qwen3_vl", "qwen3_vl_moe", "qwen2_5_vl"}:
                if backproj_inputs.get("position_ids") is None:
                    raise ValueError(
                        "Back-projection with Qwen3-VL requires `position_ids` for the second pass."
                    )
                backproj_inputs = self._normalize_qwen_vl_inputs(backproj_inputs)

            try:
                backproj_outputs = model(**backproj_inputs, output_hidden_states=False)
            except Exception as error:
                self._log_model_forward_failure(
                    raw_model, backproj_inputs, error,
                    extra_tensors={"backproj_inputs_embeds": backproj_inputs["inputs_embeds"]},
                )
                raise

            if has_any_backproj:
                # Single CE loss from the joint second pass (SAM + depth pads replaced together).
                # Apply once; use sam_backproj_ce_weight when SAM is active, else depth_backproj_ce_weight.
                backproj_ce_raw = _compute_weighted_text_ce_loss(backproj_outputs, backproj_inputs)
                if has_sam_backproj:
                    sam_backproj_ce = backproj_ce_raw
                if has_depth_backproj:
                    depth_backproj_ce = backproj_ce_raw
                if has_sam_backproj:
                    backproj_weight = float(getattr(self.finetuning_args, "sam_backproj_ce_weight", 1.0))
                else:
                    backproj_weight = float(getattr(self.finetuning_args, "depth_backproj_ce_weight", 1.0))
                text_ce_loss = text_ce_loss + backproj_weight * backproj_ce_raw
            else:
                # No loss contribution, but add 0 * logit so backward still traverses all
                # model weights and DDP's autograd hooks fire on every worker every step.
                text_ce_loss = text_ce_loss + 0.0 * backproj_outputs.logits.view(-1)[:1].sum()

        # ── v34 mask-inject: write raw pad hidden_states[-1] into the trailing carrier
        # (<|visual_token|>) positions, run a 2nd pass, add its answer CE. No W_back.
        # DDP-safe: every worker always runs the 2nd forward when the flag is on.
        v34_inject_ce = text_ce_loss.new_zeros(())
        if (run_v34_direct_inject or _v70_blind) and getattr(outputs, "hidden_states", None) is not None:
            _anchor_ids = self._get_anchor_special_token_ids()
            _sam_pad_id = _anchor_ids.get("sam_pad")
            _depth_pad_id = _anchor_ids.get("depth_pad")
            _dino_pad_id = _anchor_ids.get("dino_pad")
            # v53: gist channels are now CARRIER-reinjected too (data appends <|visual_token|> after
            # each <gdino>/<gdepth> span). Include their pads in the 1:1 pad->carrier mapping.
            _carrier_all_channels = bool(getattr(self.finetuning_args, "carrier_reinject_all_channels", False))
            _gdino_pad_id_c = _anchor_ids.get("gdino_pad") if _carrier_all_channels else None
            _gdepth_pad_id_c = _anchor_ids.get("gdepth_pad") if _carrier_all_channels else None
            _carrier_id = self._resolve_special_token_id(VISUAL_TOKEN)
            _seq_ids = inputs["input_ids"]
            _H = outputs.hidden_states[-1]  # [B, T, Hd] pass-1 finals (aligned pad reps)
            _detach_consume = bool(getattr(self.finetuning_args, "v34_detach_consume", False))

            with torch.no_grad():
                v34_base_embeds = raw_model.get_input_embeddings()(model_inputs["input_ids"])
                if rerun_embed_dtype is not None and v34_base_embeds.dtype != rerun_embed_dtype:
                    v34_base_embeds = v34_base_embeds.to(dtype=rerun_embed_dtype)

            B34, T34, H34 = v34_base_embeds.shape
            v34_flat = v34_base_embeds.detach().reshape(-1, H34)

            v34_idx: list[torch.Tensor] = []
            v34_val: list[torch.Tensor] = []
            if _carrier_id is not None and not _v70_blind:
                for _b in range(B34):
                    _row = _seq_ids[_b]
                    _pad_mask = torch.zeros_like(_row, dtype=torch.bool)
                    if _sam_pad_id is not None:
                        _pad_mask |= _row == _sam_pad_id
                    if _depth_pad_id is not None:
                        _pad_mask |= _row == _depth_pad_id
                    if _dino_pad_id is not None:
                        _pad_mask |= _row == _dino_pad_id
                    if _gdino_pad_id_c is not None:
                        _pad_mask |= _row == _gdino_pad_id_c
                    if _gdepth_pad_id_c is not None:
                        _pad_mask |= _row == _gdepth_pad_id_c
                    _pad_pos = _pad_mask.nonzero(as_tuple=False).flatten()
                    _car_pos = (_row == _carrier_id).nonzero(as_tuple=False).flatten()
                    _n = int(min(_pad_pos.numel(), _car_pos.numel()))
                    if not getattr(self, "_v53_carrier_dbg", False) and self.is_world_process_zero():
                        _cnt = lambda tid: int((_row == tid).sum()) if tid is not None else 0
                        logger.info_rank0(
                            f"[v53 carrier-inject] pads={_pad_pos.numel()} carriers={_car_pos.numel()} mapped={_n} | "
                            f"sam={_cnt(_sam_pad_id)} dino={_cnt(_dino_pad_id)} gdino={_cnt(_gdino_pad_id_c)} "
                            f"gdepth={_cnt(_gdepth_pad_id_c)} all_channels={_carrier_all_channels}"
                        )
                        self._v53_carrier_dbg = True
                    if _n == 0:
                        continue
                    # 1:1 by sequence order (data emits CARRIER*k right after each span's k pads).
                    _feat = _H[_b].index_select(0, _pad_pos[:_n].to(_H.device))
                    if _detach_consume:
                        _feat = _feat.detach()
                    v34_idx.append((_car_pos[:_n].to(v34_flat.device) + _b * T34))
                    v34_val.append(_feat.to(device=v34_flat.device, dtype=v34_flat.dtype))

            # v49p: inline point re-injection — fill <point_pad> carriers with the REFERENCED
            # SAM anchor's pass-1 hidden (pointer-target mapping), appended to the same index_put.
            if bool(getattr(self.finetuning_args, "enable_point_reinjection", False)) and not _v70_blind:
                _pt_idx, _pt_val = self._build_point_carrier_pairs(
                    input_ids=_seq_ids,
                    pass1_finals=_H,
                    labels=inputs.get("labels"),
                    pointer_targets=inputs.get("pointer_targets"),
                    base_T=T34,
                )
                for _ii, _vv in zip(_pt_idx, _pt_val):
                    v34_idx.append(_ii.to(v34_flat.device))
                    v34_val.append(_vv.to(device=v34_flat.device, dtype=v34_flat.dtype))

            # v51 GIST self-injection: the inject forward is image-blind, so the global-gist pads
            # (which read the image via attention in pass-1) would go dead. Write their pass-1
            # hiddens back into their OWN positions so gist still influences the answer here.
            _gdino_pad_id = _anchor_ids.get("gdino_pad")
            _gdepth_pad_id = _anchor_ids.get("gdepth_pad")
            # v53: when gist is carrier-reinjected, SKIP self-injection (the pads' hiddens now flow
            # into their <|visual_token|> carriers above, so self-inject would double-count).
            # v70 (COMT_V70_NO_REINJECT): NO <|visual_token|> carriers, but the image-blind student MUST
            # still SEE the image THROUGH the grounding tokens. Self-inject EVERY grounding pad's pass-1
            # (image-visible) hidden into its OWN position in the blind forward (KV copy). This is the
            # causal bottleneck WITHOUT carriers — the answer routes visual evidence through the grounding
            # pads only. (Fixes the fully-blind bug where the dominant lambda objective had no visual channel.)
            if _v70_blind:
                _gist_ids = [i for i in (_sam_pad_id, _dino_pad_id, _gdino_pad_id, _gdepth_pad_id, _depth_pad_id) if i is not None]
            else:
                _gist_ids = [] if _carrier_all_channels else [i for i in (_gdino_pad_id, _gdepth_pad_id) if i is not None]
            if _gist_ids:
                _v70_dbg_n = 0
                for _b in range(B34):
                    _row = _seq_ids[_b]
                    _gm = torch.zeros_like(_row, dtype=torch.bool)
                    for _gi in _gist_ids:
                        _gm |= _row == _gi
                    _gpos = _gm.nonzero(as_tuple=False).flatten()
                    _v70_dbg_n += int(_gpos.numel())
                    if _gpos.numel() == 0:
                        continue
                    _gfeat = _H[_b].index_select(0, _gpos.to(_H.device))
                    if _detach_consume:
                        _gfeat = _gfeat.detach()
                    v34_idx.append((_gpos.to(v34_flat.device) + _b * T34))
                    v34_val.append(_gfeat.to(device=v34_flat.device, dtype=v34_flat.dtype))
                if _v70_blind and not getattr(self, "_v70_selfinj_dbg", False) and self.is_world_process_zero():
                    logger.info_rank0(f"[v70 self-inject] grounding-pad KV copied into blind forward: {_v70_dbg_n} pads (ids={_gist_ids})")
                    self._v70_selfinj_dbg = True

            v34_inputs = dict(model_inputs)
            v34_inputs.pop("input_ids", None)
            for _vk in ("pixel_values", "pixel_values_videos", "image_grid_thw", "video_grid_thw"):
                v34_inputs.pop(_vk, None)

            if v34_idx:
                v34_flat = v34_flat.index_put((torch.cat(v34_idx),), torch.cat(v34_val), accumulate=False)
            v34_inputs["inputs_embeds"] = v34_flat.view(B34, T34, H34)
            if removed_position_ids is not None:
                v34_inputs["position_ids"] = self._make_tensor_contiguous(removed_position_ids, force_clone=True)
            if removed_rope_deltas is not None:
                v34_inputs["rope_deltas"] = self._make_tensor_contiguous(removed_rope_deltas, force_clone=True)
            if model_type in {"qwen3_vl", "qwen3_vl_moe", "qwen2_5_vl"}:
                if v34_inputs.get("position_ids") is None:
                    raise ValueError("v34 direct-inject with Qwen3-VL requires `position_ids` for the second pass.")
                v34_inputs = self._normalize_qwen_vl_inputs(v34_inputs)

            try:
                v34_outputs = model(**v34_inputs, output_hidden_states=False)   # Forward-3 STUDENT (blind + carriers)
            except Exception as error:
                self._log_model_forward_failure(
                    raw_model, v34_inputs, error,
                    extra_tensors={"v34_inputs_embeds": v34_inputs["inputs_embeds"]},
                )
                raise

            # v54b Forward-2 TEACHER: image VISIBLE + the SAME filled carriers as the student. The ONLY
            # difference vs the student is image visibility, so KL(teacher||student) isolates exactly the
            # image's contribution beyond the carriers. The carriers come from v34_flat (connected to the
            # Forward-1 pad hiddens when v34_detach_consume=False), so student-CE + KL gradients flow back
            # to the EXTRACTOR (train it to WRITE useful carriers), not only to the student (read them).
            teacher_outputs = None
            teacher_inputs = None
            if _v54b and _iter_active:
                # v65 MERGE: the extractor forward (over the fixed-point fully-filled context, image
                # VISIBLE) already IS the teacher — its carriers equal the student's v34_flat carriers
                # (fixed point) and it saw the image. Reuse it instead of a separate teacher forward.
                teacher_outputs = outputs
                teacher_inputs = _iter_ctx_inputs
            elif _v54b:
                teacher_inputs = dict(model_inputs)          # KEEPS pixel_values/image_grid_thw (image visible)
                teacher_inputs.pop("input_ids", None)
                teacher_inputs["inputs_embeds"] = v34_flat.view(B34, T34, H34)   # identical filled carriers
                if removed_position_ids is not None:
                    teacher_inputs["position_ids"] = self._make_tensor_contiguous(removed_position_ids, force_clone=True)
                if removed_rope_deltas is not None:
                    teacher_inputs["rope_deltas"] = self._make_tensor_contiguous(removed_rope_deltas, force_clone=True)
                if model_type in {"qwen3_vl", "qwen3_vl_moe", "qwen2_5_vl"}:
                    teacher_inputs = self._normalize_qwen_vl_inputs(teacher_inputs)
                try:
                    teacher_outputs = model(**teacher_inputs, output_hidden_states=False)
                except Exception as error:
                    self._log_model_forward_failure(
                        raw_model, teacher_inputs, error,
                        extra_tensors={"v54b_teacher_inputs_embeds": teacher_inputs["inputs_embeds"]},
                    )
                    raise

            if v34_idx or _v70_blind:
                # STUDENT CE (Forward-3, image-blind + carriers) — the MAIN objective (lambda).
                v34_inject_ce = _compute_weighted_text_ce_loss(v34_outputs, v34_inputs)
                text_ce_loss = text_ce_loss + _gp_lambda * v34_inject_ce
                self._wandb_student_ce = float(v34_inject_ce)   # v54b wandb: image-blind student CE
                self._wandb_mu = float(_gp_mu); self._wandb_lambda = float(_gp_lambda)
                if _v54b:
                    # TEACHER CE (Forward-2, image + carriers) — small mu, only stabilizes the teacher.
                    _teacher_ce = _compute_weighted_text_ce_loss(teacher_outputs, teacher_inputs)
                    text_ce_loss = text_ce_loss + _gp_mu * _teacher_ce
                    self._wandb_teacher_ce = float(_teacher_ce)   # v54b wandb: image+carrier teacher CE
                # CROSS-PASS KL. v54b target = image+carrier TEACHER (clean, isolates the image);
                # v54a fallback = pass-1 (image + blank carriers, messy). Teacher detached inside
                # _compute_masked_kl_loss -> KL gradient flows only to the student (+ extractor via carriers).
                _kl_teacher_out = teacher_outputs if _v54b else outputs
                _kl_teacher_in = teacher_inputs if _v54b else model_inputs
                # Track 2 (COMT_EMA_TEACHER=1; requires use_lora_ema=true): replace the same-step teacher
                # with an EMA-WEIGHTS image-visible forward — a BYOL/MoCo-style smoother target. Reuses the
                # LoraEmaCallback shadow: swap EMA in -> no_grad forward -> swap back (KL grad flows only to
                # the student, teacher is detached). Env-gated: fully inert when COMT_EMA_TEACHER is unset.
                if os.environ.get("COMT_EMA_TEACHER") and _kl_teacher_out is not None and _kl_teacher_in is not None:
                    _ema_cb = next((c for c in getattr(self.callback_handler, "callbacks", [])
                                    if type(c).__name__ == "LoraEmaCallback"), None)
                    if _ema_cb is not None and getattr(_ema_cb, "_initialized", False) and getattr(_ema_cb, "_ema", None):
                        _raw = self.accelerator.unwrap_model(model)
                        _ema_cb._apply_ema_to_model(_raw)
                        try:
                            with torch.no_grad():
                                _kl_teacher_out = model(**_kl_teacher_in, output_hidden_states=False)
                        finally:
                            _ema_cb._restore_model(_raw)
                        if not getattr(self, "_ema_teacher_dbg", False) and self.is_world_process_zero():
                            logger.info_rank0("[EMA-teacher] KL teacher = EMA-LoRA image-visible forward (Track 2)")
                            self._ema_teacher_dbg = True
                _beta = float(getattr(self.finetuning_args, "v54_cross_pass_kl_weight", 0.0))
                _gate_level = str(getattr(self.finetuning_args, "inline_teacher_gate_level", "batch")).strip().lower()
                _probe_path = os.environ.get("COMT_CE_PROBE")
                _kl_T = float(getattr(self.finetuning_args, "v54_cross_pass_kl_temperature", 1.0))
                if (_beta > 0.0 or _probe_path) and _kl_teacher_out is not None:
                    _kl_mask = self._select_inline_behavior_kl_positions(
                        model_inputs.get("input_ids"), model_inputs.get("labels")
                    )
                    if _gate_level == "sample" or _probe_path:
                        # ---- PER-SAMPLE gate (each sample's KL gated by its OWN teacher<student CE).
                        # Batch gate averaged absence hallucination in; per-sample drops KL exactly on
                        # samples where the image-teacher is WORSE than the blind student. Probe dumps here too.
                        _margin = float(getattr(self.finetuning_args, "inline_teacher_gate_margin", 0.0))
                        with torch.no_grad():
                            _stu_ce_ps = self._compute_masked_ce_loss_persample(v34_outputs.logits, v34_inputs.get("labels"), _kl_mask)
                            _tea_ce_ps = self._compute_masked_ce_loss_persample(_kl_teacher_out.logits, _kl_teacher_in.get("labels"), _kl_mask)
                        _kl_ps = self._compute_masked_kl_loss_persample(
                            v34_outputs.logits, _kl_teacher_out.logits, _kl_mask, temperature=_kl_T,
                        )
                        if _probe_path and _stu_ce_ps is not None and _tea_ce_ps is not None:
                            self._probe_dump_ce(_probe_path, _stu_ce_ps, _tea_ce_ps, _kl_ps, _margin)
                        if _gate_level == "sample" and _beta > 0.0 and _kl_ps is not None \
                                and _stu_ce_ps is not None and _tea_ce_ps is not None:
                            _finite = torch.isfinite(_stu_ce_ps) & torch.isfinite(_tea_ce_ps) & torch.isfinite(_kl_ps)
                            _gate_ps = ((_tea_ce_ps < (_stu_ce_ps - _margin)) & _finite).to(_kl_ps.dtype).detach()
                            _denom = _gate_ps.sum()
                            _v54_kl = (_gate_ps * torch.nan_to_num(_kl_ps, nan=0.0)).sum() / _denom.clamp_min(1.0)
                            text_ce_loss = text_ce_loss + _beta * _v54_kl   # gate already inside -> identical graph
                            self._wandb_v54b_kl = float(_v54_kl)
                            self._wandb_v54b_gate = float((_denom > 0).item())
                            self._wandb_v54b_gate_frac = float((_denom / max(int(_gate_ps.numel()), 1)).item())
                            self._wandb_v54b_beta = _beta
                            if not getattr(self, "_v54_kl_dbg", False) and self.is_world_process_zero():
                                logger.info_rank0(
                                    f"[v54b 3fwd SAMPLE-gate KL] kl={float(_v54_kl):.4f} "
                                    f"fired={int(_denom.item())}/{int(_gate_ps.numel())} "
                                    f"stu_ce_ps={float(torch.nanmean(_stu_ce_ps)):.3f} "
                                    f"tea_ce_ps={float(torch.nanmean(_tea_ce_ps)):.3f} "
                                    f"mu={_gp_mu:.3f} lambda={_gp_lambda:.3f} beta={_beta}"
                                )
                                self._v54_kl_dbg = True
                    else:
                        # ---- BATCH gate (original v54b): one scalar 0/1 for the whole micro-batch.
                        _stu_ce = self._compute_masked_ce_loss(v34_outputs.logits, v34_inputs.get("labels"), _kl_mask)
                        _tea_ce = self._compute_masked_ce_loss(_kl_teacher_out.logits, _kl_teacher_in.get("labels"), _kl_mask)
                        _v54_gate, _v54_pass = self._compute_inline_teacher_gate(_stu_ce, _tea_ce)
                        _v54_kl = self._compute_masked_kl_loss(
                            v34_outputs.logits, _kl_teacher_out.logits, _kl_mask, temperature=_kl_T,
                        )
                        if _v54_kl is not None and _beta > 0.0:
                            # scalar gate multiplier (not a branch) -> identical graph across DDP workers.
                            text_ce_loss = text_ce_loss + _beta * float(_v54_pass) * _v54_kl
                            self._wandb_v54b_kl = float(_v54_kl)                 # v54b wandb: cross-pass KL
                            self._wandb_v54b_gate = float(_v54_pass)
                            self._wandb_v54b_beta = _beta
                            if not getattr(self, "_v54_kl_dbg", False) and self.is_world_process_zero():
                                _mode = "v54b 3fwd(img+carrier)" if _v54b else "v54a(pass1)"
                                logger.info_rank0(
                                    f"[{_mode} KL] kl={float(_v54_kl):.4f} gate={_v54_pass} "
                                    f"stu_ce(blind)={float(_stu_ce) if _stu_ce is not None else float('nan'):.3f} "
                                    f"tea_ce={float(_tea_ce) if _tea_ce is not None else float('nan'):.3f} "
                                    f"mu={_gp_mu:.3f} lambda={_gp_lambda:.3f} beta={_beta}"
                                )
                                self._v54_kl_dbg = True
            else:
                # DDP parity: traverse student (and teacher) weights even when no carriers this micro-batch.
                text_ce_loss = text_ce_loss + 0.0 * v34_outputs.logits.view(-1)[:1].sum()
                if _v54b and teacher_outputs is not None:
                    text_ce_loss = text_ce_loss + 0.0 * teacher_outputs.logits.view(-1)[:1].sum()

        anchor_loss_weight = float(getattr(self.finetuning_args, "anchor_loss_weight", 0.0))
        anchor_sam_weight = float(getattr(self.finetuning_args, "anchor_sam_weight", 1.0))
        anchor_depth_weight = float(getattr(self.finetuning_args, "anchor_depth_weight", 1.0))
        sam_quantizer_loss_weight = float(getattr(self.finetuning_args, "sam_quantizer_loss_weight", 0.0))
        sam_prompt_distill_loss_weight = float(getattr(self.finetuning_args, "sam_prompt_distill_loss_weight", 0.0))
        sam_prompt_distill_log_scale = bool(getattr(self.finetuning_args, "sam_prompt_distill_log_scale", False))
        depth_quantizer_loss_weight = float(getattr(self.finetuning_args, "depth_quantizer_loss_weight", 0.0))
        object_depth_weight = float(getattr(self.finetuning_args, "object_depth_weight", 0.0))
        anchor_dino_weight = float(getattr(self.finetuning_args, "anchor_dino_weight", 0.0))
        combined_anchor_loss = anchor_loss_weight * (
            anchor_sam_weight * anchor_out["sam_alignment_loss"]
            + anchor_depth_weight * anchor_out["depth_alignment_loss"]
        )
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
        combined_quantizer_loss = (
            sam_quantizer_loss_weight * anchor_out["sam_quantizer_loss"]
            + depth_quantizer_loss_weight * anchor_out["depth_quantizer_loss"]
        )
        raw_distill = anchor_out["sam_prompt_distill_loss"]
        scaled_distill = torch.log1p(raw_distill) if sam_prompt_distill_log_scale else raw_distill
        combined_distill_loss = sam_prompt_distill_loss_weight * scaled_distill
        if inline_teacher_gate is None:
            inline_teacher_gate = text_ce_loss.new_zeros(())
        if inline_behavior_kl_loss is None:
            inline_behavior_kl_loss = text_ce_loss.new_zeros(())
        combined_inline_behavior_kl_loss = inline_behavior_kl_weight * inline_teacher_gate * inline_behavior_kl_loss
        pointer_ref_loss = float(getattr(self.finetuning_args, "pointer_loss_weight", 0.1)) * anchor_out.get(
            "pointer_ref_loss", text_ce_loss.new_zeros(())
        )
        pointer_ref_n = int(anchor_out.get("pointer_ref_n", text_ce_loss.new_zeros(())).item())
        pointer_ref_correct = int(anchor_out.get("pointer_ref_correct", text_ce_loss.new_zeros(())).item())
        loss = text_ce_loss + combined_anchor_loss + combined_quantizer_loss + combined_distill_loss + combined_inline_behavior_kl_loss + combined_object_depth_loss + combined_dino_loss + combined_gist_loss + pointer_ref_loss + combined_sam_empty_loss
        inline_student_region_ce = text_ce_loss.new_tensor(float("nan")) if inline_student_region_ce is None else inline_student_region_ce
        inline_teacher_region_ce = text_ce_loss.new_tensor(float("nan")) if inline_teacher_region_ce is None else inline_teacher_region_ce
        inline_behavior_kl_loss = (
            text_ce_loss.new_tensor(float("nan")) if inline_behavior_kl_loss is None else inline_behavior_kl_loss
        )
        inline_teacher_gate = text_ce_loss.new_tensor(float("nan")) if inline_teacher_gate is None else inline_teacher_gate
        inline_usage_student_region_ce = (
            text_ce_loss.new_tensor(float("nan"))
            if inline_usage_student_region_ce is None
            else inline_usage_student_region_ce
        )
        inline_usage_ablated_region_ce = (
            text_ce_loss.new_tensor(float("nan"))
            if inline_usage_ablated_region_ce is None
            else inline_usage_ablated_region_ce
        )
        inline_usage_delta_ce = (
            text_ce_loss.new_tensor(float("nan")) if inline_usage_delta_ce is None else inline_usage_delta_ce
        )

        if self.is_world_process_zero() and (int(self.state.global_step) % max(1, int(self.args.logging_steps)) == 0):
            print(
                f"TextCE: {text_ce_loss.item():.4f}; "
                f"SAMBackprojCE: {sam_backproj_ce.item():.4f}; "
                f"DepthBackprojCE: {depth_backproj_ce.item():.4f}; "
                f"V34InjectCE: {v34_inject_ce.item():.4f}; "
                f"SAMBCE: {anchor_out['sam_bce_loss'].item():.4f}; "
                f"SAMDice: {anchor_out['sam_dice_loss'].item():.4f}; "
                f"SAMAlign: {anchor_out['sam_alignment_loss'].item():.4f}; "
                f"SamEmpty: {float(anchor_out.get('sam_empty_loss', 0.0) or 0.0):.4f}; "
                f"SamEmptyActive: {float(anchor_out.get('sam_empty_active', 0.0) or 0.0):.0f}; "
                f"SAMQuant: {anchor_out['sam_quantizer_loss'].item():.4f}; "
                f"SAMDistill: {anchor_out['sam_prompt_distill_loss'].item():.4f}; "
                f"DepthAlign: {anchor_out['depth_alignment_loss'].item():.4f}; "
                f"DepthQuant: {anchor_out['depth_quantizer_loss'].item():.4f}; "
                f"SAMActive: {anchor_out['sam_active'].item():.0f}; "
                f"DepthActive: {anchor_out['depth_active'].item():.0f}; "
                f"ObjDepth: {anchor_out.get('object_depth_loss', text_ce_loss.new_zeros(())).item():.4f}; "
                f"ObjDepthActive: {anchor_out.get('object_depth_active', text_ce_loss.new_zeros(())).item():.0f}; "
                f"Dino: {anchor_out.get('dino_loss', text_ce_loss.new_zeros(())).item():.4f}; "
                f"DinoActive: {anchor_out.get('dino_active', text_ce_loss.new_zeros(())).item():.0f}; "
                f"GistDino: {anchor_out.get('gist_dino_loss', text_ce_loss.new_zeros(())).item():.4f}; "
                f"GistDepth: {anchor_out.get('gist_depth_loss', text_ce_loss.new_zeros(())).item():.4f}; "
                f"GistDinoActive: {anchor_out.get('gist_dino_active', text_ce_loss.new_zeros(())).item():.0f}; "
                f"AnchorWeighted: {combined_anchor_loss.item():.4f}; "
                f"QuantWeighted: {combined_quantizer_loss.item():.4f}; "
                f"DistillWeighted: {combined_distill_loss.item():.4f}; "
                f"PtrRef: {pointer_ref_loss.item():.4f}; "
                f"PtrAcc: {(pointer_ref_correct / pointer_ref_n) if pointer_ref_n else float('nan'):.2f}({pointer_ref_n}); "
                f"InlineStudentPostAnchorCE: {inline_student_region_ce.item():.4f}; "
                f"InlineTeacherPostAnchorCE: {inline_teacher_region_ce.item():.4f}; "
                f"InlineTeacherGate: {inline_teacher_gate.item():.4f}; "
                f"InlineBehaviorKL: {inline_behavior_kl_loss.item():.4f}; "
                f"InlineKLWeighted: {combined_inline_behavior_kl_loss.item():.4f}; "
                f"InlineUsageBasePostAnchorCE: {inline_usage_student_region_ce.item():.4f}; "
                f"InlineUsageAblatedPostAnchorCE: {inline_usage_ablated_region_ce.item():.4f}; "
                f"InlineUsageDeltaCE: {inline_usage_delta_ce.item():.4f}; "
                f"Total: {loss.item():.4f}"
            )

        if wandb is not None:
            try:
                if self.is_world_process_zero():
                    step = int(self.state.global_step)
                    if step != self._last_wandb_step:
                        # Deprecated feature channels: log ONLY when they carry signal (nonzero
                        # finite). Keeps retired sections (v54b, quantizer, inline, depth-distill)
                        # out of new wandb projects while auto-reviving if a flag is turned back on.
                        _DEPRECATED_WANDB_KEYS = {
                            "loss/sam_backproj_ce", "loss/depth_backproj_ce",
                            "loss/sam_quantizer_loss", "loss/sam_prompt_distill_loss",
                            "loss/depth_alignment_loss", "loss/depth_quantizer_loss",
                            "loss/quantizer_weighted_loss", "loss/distill_weighted_loss",
                            "loss/inline_behavior_kl", "loss/inline_behavior_kl_weighted",
                            "loss/inline_student_post_anchor_ce", "loss/inline_teacher_post_anchor_ce",
                            "loss/inline_usage_base_post_anchor_ce", "loss/inline_usage_ablated_post_anchor_ce",
                            "loss/inline_usage_delta_ce", "anchor/inline_teacher_gate",
                            "anchor/depth_active",
                            "v54b/student_ce_blind", "v54b/teacher_ce_img_carrier",
                            "v54b/cross_pass_kl", "v54b/kl_gate", "v54b/mu", "v54b/lambda", "v54b/beta",
                        }
                        def _filter_deprecated(d):
                            import math as _math
                            out = {}
                            for k, v in d.items():
                                if k in _DEPRECATED_WANDB_KEYS:
                                    try:
                                        fv = float(v)
                                    except Exception:
                                        continue
                                    if fv == 0.0 or _math.isnan(fv) or _math.isinf(fv):
                                        continue
                                out[k] = v
                            return out
                        wandb.log(
                            _filter_deprecated({
                                "loss/text_ce_loss": text_ce_loss.item(),
                                "loss/sam_backproj_ce": sam_backproj_ce.item(),
                                "loss/depth_backproj_ce": depth_backproj_ce.item(),
                                "loss/sam_bce_loss": anchor_out["sam_bce_loss"].item(),
                                "loss/sam_dice_loss": anchor_out["sam_dice_loss"].item(),
                                "loss/sam_alignment_loss": anchor_out["sam_alignment_loss"].item(),
                                "loss/sam_quantizer_loss": anchor_out["sam_quantizer_loss"].item(),
                                "loss/sam_prompt_distill_loss": anchor_out["sam_prompt_distill_loss"].item(),
                                "loss/depth_alignment_loss": anchor_out["depth_alignment_loss"].item(),
                                "loss/depth_quantizer_loss": anchor_out["depth_quantizer_loss"].item(),
                                "loss/anchor_weighted_loss": combined_anchor_loss.item(),
                                "loss/quantizer_weighted_loss": combined_quantizer_loss.item(),
                                "loss/distill_weighted_loss": combined_distill_loss.item(),
                                "loss/inline_behavior_kl": inline_behavior_kl_loss.item(),
                                "loss/inline_behavior_kl_weighted": combined_inline_behavior_kl_loss.item(),
                                "loss/total_loss": loss.item(),
                                "loss/inline_student_post_anchor_ce": inline_student_region_ce.item(),
                                "loss/inline_teacher_post_anchor_ce": inline_teacher_region_ce.item(),
                                "loss/inline_usage_base_post_anchor_ce": inline_usage_student_region_ce.item(),
                                "loss/inline_usage_ablated_post_anchor_ce": inline_usage_ablated_region_ce.item(),
                                "loss/inline_usage_delta_ce": inline_usage_delta_ce.item(),
                                "anchor/inline_teacher_gate": inline_teacher_gate.item(),
                                "anchor/sam_active": anchor_out["sam_active"].item(),
                                "anchor/depth_active": anchor_out["depth_active"].item(),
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
                                # ── v54b 3-forward KL metrics ──
                                "v54b/student_ce_blind": getattr(self, "_wandb_student_ce", 0.0),
                                "v54b/teacher_ce_img_carrier": getattr(self, "_wandb_teacher_ce", 0.0),
                                "v54b/cross_pass_kl": getattr(self, "_wandb_v54b_kl", 0.0),
                                "v54b/kl_gate": getattr(self, "_wandb_v54b_gate", 0.0),
                                "v54b/mu": getattr(self, "_wandb_mu", 0.0),
                                "v54b/lambda": getattr(self, "_wandb_lambda", 0.0),
                                "v54b/beta": getattr(self, "_wandb_v54b_beta", 0.0),
                            }),
                            step=step,
                        )
                        optional_metric_keys = (
                            "sam_quantizer_codebook_perplexity",
                            "sam_quantizer_usage_fraction",
                            "sam_quantizer_dead_code_fraction",
                            "depth_quantizer_codebook_perplexity",
                            "depth_quantizer_usage_fraction",
                            "depth_quantizer_dead_code_fraction",
                        )
                        optional_metrics = {
                            f"quantizer/{key}": anchor_out[key].item()
                            for key in optional_metric_keys
                            if key in anchor_out and torch.is_tensor(anchor_out[key])
                            and float(anchor_out[key].item()) != 0.0
                        }
                        if optional_metrics:
                            wandb.log(optional_metrics, step=step)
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
