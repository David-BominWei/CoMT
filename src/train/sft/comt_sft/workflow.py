# Copyright 2025 HuggingFace Inc. and the LlamaFactory team.
#
# This code is inspired by the HuggingFace's transformers library.
# https://github.com/huggingface/transformers/blob/v4.40.0/examples/pytorch/summarization/run_summarization.py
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

from typing import TYPE_CHECKING, Optional

from llamafactory.data import CoMTDataCollatorWith4DAttentionMask, get_dataset, get_template_and_fix_tokenizer
from llamafactory.extras.constants import IGNORE_INDEX
from llamafactory.extras.logging import get_logger
from llamafactory.extras.misc import calculate_tps
from llamafactory.extras.packages import is_transformers_version_greater_than
from llamafactory.extras.ploting import plot_loss
from llamafactory.model import load_model, load_tokenizer
from llamafactory.train.trainer_utils import create_modelcard_and_push
from .metric import ComputeAccuracy, ComputeSimilarity, eval_logit_processor
from .trainer import CoMTTrainer
from llamafactory.train.lora_ema import LoraEmaCallback
from llamafactory.train.full_ema import FullEmaCallback

from .anchor_backbones import load_anchor_backbones, normalize_anchor_model_ids, set_sam_image_resolution
from .anchor_supervisor import AnchorSupervisor
from .codebook import build_visual_code_tokens
from .depth_branch import DEPTH_END_TOKEN, DEPTH_PAD_TOKEN, DEPTH_START_TOKEN, DepthBranch
from .sam_branch import SAM_EMPTY_TOKEN, SAM_END_TOKEN, SAM_PAD_TOKEN, SAM_START_TOKEN, SamBranch, set_mask_resolution, set_mask_redirect_dir
from .visual_token_bridge import VisualTokenBridge

if TYPE_CHECKING:
    from transformers import Seq2SeqTrainingArguments, TrainerCallback

    from llamafactory.hparams import DataArguments, FinetuningArguments, GeneratingArguments, ModelArguments


logger = get_logger(__name__)


def _validate_run_naming(finetuning_args, training_args) -> None:
    """Fail-fast guardrail against version-name confusion (added 2026-08-22).

    The CoMT versioning convention: the run_name carries EXACTLY ONE leading `v<N>`
    architecture-version token, and that number determines the re-injection line:
        * v70 and above  -> NO re-injection  (2-forward / bottleneck line)
        * below v70      -> re-injection ON  (carrier/v34 hidden-inject line)
    Component provenance (a depth encoder, a pointer head, etc.) must be described by
    NAME, never by embedding a second `v<M>` token -- e.g. `v70_danative`, NOT
    `v70_v64depth` (which reads as if the whole model were v64 = a re-injection model).

    This function refuses to start training when the run_name violates the convention,
    so a mislabelled checkpoint can never be produced again. Bypass (not recommended):
    set env COMT_SKIP_NAME_CHECK=1.
    """
    import os
    import re

    if os.environ.get("COMT_SKIP_NAME_CHECK", "") == "1":
        return

    run_name = (getattr(training_args, "run_name", None)
                or os.path.basename(str(getattr(training_args, "output_dir", "") or "").rstrip("/")))
    if not run_name:
        return  # nothing to check

    # strip a leading "comt_" prefix so "comt_v70_danative_r64" and "v70_danative_r64" behave identically
    name = run_name[len("comt_"):] if run_name.startswith("comt_") else run_name

    # RL runs live in a SEPARATE naming space (added 2026-09-13): the SFT architecture-line
    # convention below does NOT apply to them. An RL run is `v<gen>-rl-v<base>` (e.g. `v0-rl-v80`):
    # <gen> = RL generation (v0 = first), <base> = the SFT architecture it fine-tunes on top of.
    # We route these to a dedicated check so RL provenance never mixes with the SFT v-line rules.
    is_rl = bool(getattr(finetuning_args, "rl_enable", False)) or (
        re.search(r"(?<![A-Za-z0-9])rl(?![A-Za-z0-9])", name) is not None
    )
    if is_rl:
        _validate_rl_run_naming(run_name, name)
        return

    # every architecture-version token: a 'v' followed by digits (optional letter suffix like v54b).
    # NB: "r64" / "_64" do NOT match (must start with 'v'), so LoRA-rank suffixes are safe.
    vtokens = re.findall(r"(?<![A-Za-z0-9])v(\d+)[a-z]?", name)
    if not vtokens:
        return  # non-versioned run name (smoke/ablation) -> skip

    # RULE 1: at most one architecture-version token in the name.
    if len(vtokens) > 1:
        raise ValueError(
            f"[CoMT naming guard] run_name '{run_name}' embeds MULTIPLE version tokens "
            f"v{vtokens} -> ambiguous architecture line. Use ONE leading version and name the "
            f"component instead (e.g. 'v70_danative', not 'v70_v64depth'). "
            f"Set COMT_SKIP_NAME_CHECK=1 to bypass."
        )

    # RULE 2: leading version <-> re-injection consistency.
    major = int(vtokens[0])
    reinject_on = bool(getattr(finetuning_args, "v34_direct_hidden_inject", False)
                       or getattr(finetuning_args, "enable_visual_token_append", False))
    expect_reinject = major < 70
    if reinject_on != expect_reinject:
        line = "re-injection ON (carrier/v34)" if expect_reinject else "NO re-injection (2-forward/bottleneck)"
        got = "ON" if reinject_on else "OFF"
        raise ValueError(
            f"[CoMT naming guard] run_name '{run_name}' is v{major} -> expected {line}, "
            f"but v34_direct_hidden_inject/enable_visual_token_append imply re-injection={got}. "
            f"Either fix the version number in run_name or the re-injection flags. "
            f"(v70+ = no-reinject; below v70 = re-injection.) Set COMT_SKIP_NAME_CHECK=1 to bypass."
        )

    logger.info(f"[CoMT naming guard] run_name '{run_name}' OK "
                f"(v{major}, re-injection {'ON' if reinject_on else 'OFF'}).")


def _validate_rl_run_naming(run_name: str, name: str) -> None:
    """Naming guard for RL runs (added 2026-09-13), kept separate from the SFT v-line rules.

    Convention: `v<gen>-rl-v<base>` (dashes or underscores interchangeable, optional suffix).
        <gen>  = RL generation   (v0 = first RL run)
        <base> = the SFT architecture the RL run builds on (e.g. v80)
    Examples: `v0-rl-v80`, `v0_rl_v80_seed7`, `v1-rl-v80-lr5e6`.

    Unlike the SFT guard, TWO version tokens are expected and required here (gen + base), so the
    SFT "exactly one v-token" rule (RULE 1) is deliberately not applied. The re-injection
    consistency check (RULE 2) is also skipped: an RL run inherits the base model's architecture
    wholesale, so its provenance is the `-v<base>` token, not the current re-injection flags.
    Bypass with COMT_SKIP_NAME_CHECK=1.
    """
    import re

    m = re.fullmatch(r"v(\d+)[-_]rl[-_]v(\d+)([-_].*)?", name)
    if m is None:
        raise ValueError(
            f"[CoMT naming guard] RL run_name '{run_name}' must match 'v<gen>-rl-v<base>' "
            f"(e.g. 'v0-rl-v80' = first RL run on top of v80). Dashes or underscores, optional "
            f"suffix like '_seed7'. Set COMT_SKIP_NAME_CHECK=1 to bypass."
        )
    gen, base = int(m.group(1)), int(m.group(2))
    logger.info(
        f"[CoMT naming guard] RL run_name '{run_name}' OK (rl gen v{gen} on top of base v{base})."
    )


def _get_token_id_if_present(tokenizer_like, token: str) -> int | None:
    get_vocab = getattr(tokenizer_like, "get_vocab", None)
    if callable(get_vocab):
        vocab = get_vocab()
        if token in vocab:
            return int(vocab[token])
        return None

    convert_tokens_to_ids = getattr(tokenizer_like, "convert_tokens_to_ids", None)
    if not callable(convert_tokens_to_ids):
        return None

    token_id = convert_tokens_to_ids(token)
    if token_id is None:
        return None

    unk_token_id = getattr(tokenizer_like, "unk_token_id", None)
    if unk_token_id is not None and token_id == unk_token_id:
        convert_ids_to_tokens = getattr(tokenizer_like, "convert_ids_to_tokens", None)
        if callable(convert_ids_to_tokens) and convert_ids_to_tokens(token_id) != token:
            return None

    return int(token_id)


def _require_token_id(tokenizer_like, token: str) -> int:
    token_id = _get_token_id_if_present(tokenizer_like, token)
    if token_id is None:
        raise ValueError(f"Required CoMT special token `{token}` is missing from tokenizer.")
    return token_id


def _infer_model_hidden_size(model) -> int:
    input_embeddings = model.get_input_embeddings()
    if input_embeddings is not None and hasattr(input_embeddings, "weight"):
        return int(input_embeddings.weight.shape[-1])

    config = getattr(model, "config", None)
    hidden_size = getattr(config, "hidden_size", None)
    if hidden_size is not None:
        return int(hidden_size)

    text_config = getattr(config, "text_config", None)
    hidden_size = getattr(text_config, "hidden_size", None)
    if hidden_size is not None:
        return int(hidden_size)

    raise ValueError("Unable to infer model hidden size for CoMT anchor branches.")


def _build_anchor_supervisor(model, tokenizer, finetuning_args, training_args=None) -> AnchorSupervisor | None:
    anchor_model_ids = set(normalize_anchor_model_ids(getattr(finetuning_args, "anchor_model_id", None)))
    if len(anchor_model_ids) == 0:
        return None

    hidden_size = _infer_model_hidden_size(model)
    # Dynamic-resolution: set SAM mask-supervision + teacher-image resolution once per process (DDP-safe).
    sam_mask_res = int(getattr(finetuning_args, "sam_mask_resolution", 256))
    set_mask_resolution(sam_mask_res)
    set_sam_image_resolution(sam_mask_res)
    set_mask_redirect_dir(getattr(finetuning_args, "sam_mask_redirect_dir", "") or None)
    backbones = load_anchor_backbones(
        finetuning_args.anchor_model_id,
        device="cpu",
        sam3_teacher_bf16=bool(getattr(finetuning_args, "sam3_teacher_bf16", False)),
    )

    sam_branch = None
    if "sam3" in anchor_model_ids:
        sam_warmup_optimizer_steps = int(getattr(finetuning_args, "sam_quantizer_warmup_steps", 0))
        sam_accum = int(getattr(training_args, "gradient_accumulation_steps", 1)) if training_args is not None else 1
        sam_warmup_forward_calls = max(0, sam_warmup_optimizer_steps * sam_accum)
        sam_branch = SamBranch(
            hidden_size=hidden_size,
            backbones=backbones,
            sam_token_id=_require_token_id(tokenizer, SAM_PAD_TOKEN),
            sam_start_token_id=_get_token_id_if_present(tokenizer, SAM_START_TOKEN),
            sam_end_token_id=_get_token_id_if_present(tokenizer, SAM_END_TOKEN),
            sam_empty_token_id=_get_token_id_if_present(tokenizer, SAM_EMPTY_TOKEN),
            sam_empty_loss_weight=float(getattr(finetuning_args, "sam_empty_loss_weight", 0.0)),
            use_response_only=bool(getattr(finetuning_args, "sam_anchor_use_response_only", True)),
            bce_weight=float(getattr(finetuning_args, "sam_bce_loss_weight", 1.0)),
            dice_weight=float(getattr(finetuning_args, "sam_dice_loss_weight", 1.0)),
            quantizer_mode=str(getattr(finetuning_args, "sam_quantizer_mode", "none")),
            quantizer_bottleneck_dim=getattr(finetuning_args, "sam_quantizer_bottleneck_dim", None),
            quantizer_codebook_size=int(getattr(finetuning_args, "sam_quantizer_codebook_size", 128)),
            quantizer_commitment_weight=float(getattr(finetuning_args, "quantizer_commitment_weight", 0.25)),
            quantizer_codebook_weight=float(getattr(finetuning_args, "quantizer_codebook_weight", 1.0)),
            quantizer_entropy_weight=float(getattr(finetuning_args, "quantizer_entropy_weight", 0.0)),
            quantizer_warmup_forward_calls=sam_warmup_forward_calls,
            quantizer_use_residual=not bool(getattr(finetuning_args, "sam_quantizer_non_residual", False)),
            quantizer_n_splits=int(getattr(finetuning_args, "sam_quantizer_num_splits", 1)),
            enable_back_projection=bool(getattr(finetuning_args, "enable_sam_backproj", False)),
            direct_reinject=bool(getattr(finetuning_args, "enable_direct_reinject", False)),
            visual_token_id=_get_token_id_if_present(tokenizer, "<|visual_token|>"),
            visual_token_append=bool(getattr(finetuning_args, "enable_visual_token_append", False)),
            enable_object_depth=bool(getattr(finetuning_args, "enable_object_depth", False)),
            object_depth_margin=float(getattr(finetuning_args, "object_depth_margin", 0.1)),
            object_depth_masks_dir=getattr(finetuning_args, "object_depth_masks_dir", None),
            enable_dino_head=bool(getattr(finetuning_args, "enable_dino_head", False)),
            dino_masks_dir=getattr(finetuning_args, "dino_masks_dir", None),
            dino_feature_dim=int(getattr(finetuning_args, "dino_feature_dim", 1024)),
            dino_tau=float(getattr(finetuning_args, "dino_tau", 0.07)),
            dino_queue_size=int(getattr(finetuning_args, "dino_queue_size", 4096)),
            dino_center_ema=bool(getattr(finetuning_args, "dino_center_ema", True)),
            dino_center_momentum=float(getattr(finetuning_args, "dino_center_momentum", 0.99)),
            dino_use_dedicated_span=bool(getattr(finetuning_args, "dino_use_dedicated_span", False)),
            dino_start_token_id=_get_token_id_if_present(tokenizer, "<|dino_start|>"),
            dino_end_token_id=_get_token_id_if_present(tokenizer, "<|dino_end|>"),
            dino_pad_token_id=_get_token_id_if_present(tokenizer, "<|dino_pad|>"),
            enable_gist_head=bool(getattr(finetuning_args, "enable_gist_head", False)),
            gdino_token_ids=(
                _get_token_id_if_present(tokenizer, "<|gdino_start|>"),
                # 2026-10-22 g16: a tuple of every gdino pad id when the tokenizer has <|gdino_pad_1..N|> (distinct
                # per-position pads); the single <|gdino_pad|> id otherwise. sam_branch matches pads with _eq_pad().
                (lambda _ids: _ids[0] if len(_ids) == 1 else (tuple(_ids) if _ids else None))(
                    [i for i in [_get_token_id_if_present(tokenizer, "<|gdino_pad|>")]
                     + [_get_token_id_if_present(tokenizer, f"<|gdino_pad_{k}|>") for k in range(1, 65)] if i is not None]),
                _get_token_id_if_present(tokenizer, "<|gdino_end|>"),
            ),
            gdepth_token_ids=(
                _get_token_id_if_present(tokenizer, "<|gdepth_start|>"),
                _get_token_id_if_present(tokenizer, "<|gdepth_pad|>"),
                _get_token_id_if_present(tokenizer, "<|gdepth_end|>"),
            ),
            global_gist_dir=getattr(finetuning_args, "global_gist_dir", None),
            cache_key_root=getattr(finetuning_args, "cache_key_root", "") or None,
            v80_field_recon=bool(getattr(finetuning_args, "v80_field_recon", False)),
            v80_loss_mode=str(getattr(finetuning_args, "v80_loss_mode", "gc_rc")),
            v80_dino_field_recon=bool(getattr(finetuning_args, "v80_dino_field_recon", False)),
            dino_field_dir=getattr(finetuning_args, "dino_field_dir", None) or None,
            gdepth_field_dir=getattr(finetuning_args, "gdepth_field_dir", None) or None,
            gdepth_level_loss_weight=getattr(finetuning_args, "gdepth_level_loss_weight", 1.0),
            gdepth_tokens_per_level=getattr(finetuning_args, "gdepth_tokens_per_level", 1),
            v80_decoder_d_model=int(getattr(finetuning_args, "v80_decoder_d_model", 256)),
            v80_decoder_layers=int(getattr(finetuning_args, "v80_decoder_layers", 2)),
            v80_learn_queries=bool(getattr(finetuning_args, "v80_learn_queries", False)),
            dino_field_loss_weight=float(getattr(finetuning_args, "dino_field_loss_weight", 1.0)),
            gdino_field_loss_weight=float(getattr(finetuning_args, "gdino_field_loss_weight", 1.0)),
            gdepth_head_mode=str(getattr(finetuning_args, "gdepth_head_mode", "infonce")),
            gdepth_recon_mlp_hidden=int(getattr(finetuning_args, "gdepth_recon_mlp_hidden", 512)),
            gdepth_recon_use_conv=bool(getattr(finetuning_args, "gdepth_recon_use_conv", True)),
            gdepth_rec_weight=float(getattr(finetuning_args, "gdepth_rec_weight", 1.0)),
            gdepth_grad_weight=float(getattr(finetuning_args, "gdepth_grad_weight", 0.5)),
            gdepth_rank_weight=float(getattr(finetuning_args, "gdepth_rank_weight", 0.1)),
            gdepth_huber_delta=float(getattr(finetuning_args, "gdepth_huber_delta", 0.1)),
            gdepth_rank_pairs=int(getattr(finetuning_args, "gdepth_rank_pairs", 1024)),
            gdepth_rank_tau=float(getattr(finetuning_args, "gdepth_rank_tau", 0.03)),
            gdepth_rank_margin=float(getattr(finetuning_args, "gdepth_rank_margin", 0.0)),
            gdepth_da_tau=float(getattr(finetuning_args, "gdepth_da_tau", 0.07)),
            gdepth_da_queue=int(getattr(finetuning_args, "gdepth_da_queue", 4096)),
            gdepth_da_exclude_same_image=bool(getattr(finetuning_args, "gdepth_da_exclude_same_image", True)),
        )

    depth_branch = None
    if "depth" in anchor_model_ids:
        warmup_optimizer_steps = int(getattr(finetuning_args, "depth_quantizer_warmup_steps", 0))
        accum = int(getattr(training_args, "gradient_accumulation_steps", 1)) if training_args is not None else 1
        warmup_forward_calls = max(0, warmup_optimizer_steps * accum)
        depth_branch = DepthBranch(
            hidden_size=hidden_size,
            backbones=backbones,
            depth_token_id=_require_token_id(tokenizer, DEPTH_PAD_TOKEN),
            depth_start_token_id=_get_token_id_if_present(tokenizer, DEPTH_START_TOKEN),
            depth_end_token_id=_get_token_id_if_present(tokenizer, DEPTH_END_TOKEN),
            use_response_only=bool(getattr(finetuning_args, "sam_anchor_use_response_only", True)),
            quantizer_mode=str(getattr(finetuning_args, "depth_quantizer_mode", "none")),
            quantizer_bottleneck_dim=getattr(finetuning_args, "depth_quantizer_bottleneck_dim", None),
            quantizer_codebook_size=int(getattr(finetuning_args, "depth_quantizer_codebook_size", 128)),
            quantizer_commitment_weight=float(getattr(finetuning_args, "quantizer_commitment_weight", 0.25)),
            quantizer_codebook_weight=float(getattr(finetuning_args, "quantizer_codebook_weight", 1.0)),
            quantizer_entropy_weight=float(getattr(finetuning_args, "quantizer_entropy_weight", 0.0)),
            quantizer_warmup_forward_calls=warmup_forward_calls,
            quantizer_use_residual=not bool(getattr(finetuning_args, "depth_quantizer_non_residual", False)),
            quantizer_use_input_norm=bool(getattr(finetuning_args, "quantizer_use_input_norm", False)),
            quantizer_revival_threshold=float(getattr(finetuning_args, "quantizer_revival_threshold", 0.0)),
            enable_back_projection=bool(getattr(finetuning_args, "enable_depth_backproj", False)),
            direct_reinject=bool(getattr(finetuning_args, "enable_direct_reinject", False)),
            visual_token_id=_get_token_id_if_present(tokenizer, "<|visual_token|>"),
            visual_token_append=bool(getattr(finetuning_args, "enable_visual_token_append", False)),
            projector_minimal=bool(getattr(finetuning_args, "depth_projector_minimal", False)),
            alignment_mode=str(getattr(finetuning_args, "depth_alignment_mode", "mse")),
            contrastive_tau=float(getattr(finetuning_args, "depth_contrastive_tau", 0.07)),
            contrastive_queue_size=int(getattr(finetuning_args, "depth_contrastive_queue_size", 1024)),
            variance_weight=float(getattr(finetuning_args, "depth_variance_weight", 0.0)),
            center_ema=bool(getattr(finetuning_args, "depth_center_ema", True)),
            center_momentum=float(getattr(finetuning_args, "depth_center_momentum", 0.99)),
        )

    pointer_head = None
    pointer_projector = None
    _use_projection = bool(getattr(finetuning_args, "pointer_projection", False))
    if bool(getattr(finetuning_args, "enable_pointer_head", False)):
        if _use_projection:
            # v70_fixed: feature-regression pointer. Build ONLY the projector (skip the classification
            # head so its params aren't unused under DDP find_unused_parameters).
            from .anchor_supervisor import PointerProjector

            pointer_projector = PointerProjector(
                hidden_size, int(getattr(finetuning_args, "pointer_projector_hidden", 0))
            )
        else:
            from .anchor_supervisor import PointerHead

            pointer_head = PointerHead(
                hidden_size, int(getattr(finetuning_args, "pointer_head_dim", 256))
            )

    return AnchorSupervisor(
        sam_branch=sam_branch,
        depth_branch=depth_branch,
        pointer_head=pointer_head,
        pointer_projector=pointer_projector,
        sam_quantizer_loss_weight=float(getattr(finetuning_args, "sam_quantizer_loss_weight", 0.0)),
        sam_prompt_distill_loss_weight=float(getattr(finetuning_args, "sam_prompt_distill_loss_weight", 0.0)),
        depth_quantizer_loss_weight=float(getattr(finetuning_args, "depth_quantizer_loss_weight", 0.0)),
    )


def _build_visual_token_bridge(model, finetuning_args) -> VisualTokenBridge | None:
    if not bool(
        getattr(finetuning_args, "enable_visual_token_block", False)
        or getattr(finetuning_args, "enable_inline_teacher_rerun", False)
    ):
        return None

    hidden_size = _infer_model_hidden_size(model)
    return VisualTokenBridge(
        hidden_size=hidden_size,
        total_budget=int(getattr(finetuning_args, "visual_token_total_budget", 6)),
        depth_budget=int(getattr(finetuning_args, "visual_token_depth_budget", 2)),
        sam_budget=int(getattr(finetuning_args, "visual_token_sam_budget", 4)),
        student_mode=str(getattr(finetuning_args, "visual_token_student_mode", "soft")),
    )


def _maybe_extend_visual_code_tokens(model_args, finetuning_args) -> None:
    tokens_to_add: list[str] = []

    if bool(getattr(finetuning_args, "enable_visual_code_prediction", False)):
        tokens_to_add.extend(build_visual_code_tokens(
            int(getattr(finetuning_args, "visual_codebook_size", 128)),
            prefix=str(getattr(finetuning_args, "visual_code_token_prefix", "vcode")),
        ))

    if bool(getattr(finetuning_args, "enable_sam_code_prediction", False)):
        tokens_to_add.extend(build_visual_code_tokens(
            int(getattr(finetuning_args, "sam_codebook_size", 128)),
            prefix=str(getattr(finetuning_args, "sam_code_token_prefix", "scode")),
        ))

    if not tokens_to_add:
        return

    existing_tokens = list(getattr(model_args, "add_tokens", None) or [])
    existing_set = set(existing_tokens)
    missing_tokens = [t for t in tokens_to_add if t not in existing_set]
    if missing_tokens:
        model_args.add_tokens = existing_tokens + missing_tokens


def run_comt(
    model_args: "ModelArguments",
    data_args: "DataArguments",
    training_args: "Seq2SeqTrainingArguments",
    finetuning_args: "FinetuningArguments",
    generating_arguments: "GeneratingArguments",
    callbacks: Optional[list["TrainerCallback"]] = None,
):
    # enable_anchor_tokens=False is allowed for pure-SFT ablations (anchor_supervisor stays None)

    # naming guardrail: refuse to train a mislabelled run (e.g. a v70 no-reinject model named "v64...")
    if training_args.do_train:
        _validate_run_naming(finetuning_args, training_args)

    _maybe_extend_visual_code_tokens(model_args, finetuning_args)
    tokenizer_module = load_tokenizer(model_args)
    tokenizer = tokenizer_module["tokenizer"]
    template = get_template_and_fix_tokenizer(tokenizer, data_args)
    dataset_modules = get_dataset(template, model_args, data_args, training_args, stage="comt", finetuning_args=finetuning_args, **tokenizer_module)
    model = load_model(tokenizer, model_args, finetuning_args, training_args.do_train)

    # build anchor supervisor
    anchor_supervisor = None
    if finetuning_args.anchor_model_id is not None:
        anchor_supervisor = _build_anchor_supervisor(model, tokenizer, finetuning_args, training_args)
    if finetuning_args.enable_anchor_tokens and anchor_supervisor is None:
        raise ValueError("`anchor_model_id` is required when `enable_anchor_tokens` is enabled.")

    # Warm-start anchor supervisor from a pretrained checkpoint (for two-stage VQ training).
    # Stage-1 trains with a soft quantizer; stage-2 loads stage-1 weights then enables VQ.
    pretrained_anchor_path = getattr(finetuning_args, "pretrained_anchor_supervisor_path", None)
    if pretrained_anchor_path and anchor_supervisor is not None:
        import os as _os
        if _os.path.isfile(pretrained_anchor_path):
            import torch as _torch
            state_dict = _torch.load(pretrained_anchor_path, map_location="cpu")
            current_shapes = {k: v.shape for k, v in anchor_supervisor.state_dict().items()}
            filtered = {k: v for k, v in state_dict.items()
                        if k in current_shapes and current_shapes[k] == v.shape}
            skipped = [k for k in state_dict if k not in filtered]
            missing, unexpected = anchor_supervisor.load_state_dict(filtered, strict=False)
            logger.info_rank0(
                f"Anchor supervisor warm-started from: {pretrained_anchor_path} "
                f"(loaded={len(filtered)}, shape_skipped={skipped}, missing={missing}, unexpected={unexpected})"
            )
        else:
            logger.warning_rank0(
                f"`pretrained_anchor_supervisor_path` set but file not found: {pretrained_anchor_path}"
            )

    visual_token_bridge = _build_visual_token_bridge(model, finetuning_args)

    if getattr(model, "is_quantized", False) and not training_args.do_train:
        setattr(model, "_hf_peft_config_loaded", True)  # hack here: make model compatible with prediction

    data_collator = CoMTDataCollatorWith4DAttentionMask(
        template=template,
        model=model if not training_args.predict_with_generate else None,
        pad_to_multiple_of=8 if training_args.do_train else None,  # for shift short attention
        label_pad_token_id=IGNORE_INDEX if data_args.ignore_pad_token_for_loss else tokenizer.pad_token_id,
        block_diag_attn=model_args.block_diag_attn,
        attn_implementation=getattr(model.config, "_attn_implementation", None),
        compute_dtype=model_args.compute_dtype,
        **tokenizer_module,
    )

    available_train_datasets = []
    if isinstance(dataset_modules, list):
        for module in dataset_modules:
            if module is None:
                continue
            train_ds = module.get("train_dataset")
            if train_ds is not None:
                available_train_datasets.append(train_ds)
    else:
        train_ds = dataset_modules.get("train_dataset")
        if train_ds is not None:
            available_train_datasets.append(train_ds)

    primary_train_dataset = available_train_datasets[0] if available_train_datasets else None
    if primary_train_dataset is None:
        raise ValueError("No CoMT training dataset is available. Please check dataset and stage settings.")
    if len(available_train_datasets) > 1:
        logger.warning_rank0(
            "Detected multiple CoMT stage datasets, but stage-specific datasets are deprecated. "
            "Using a single shared training dataset for all stages."
        )

    # Metric utils
    metric_module = {}
    if model_args.use_kt:
        if training_args.predict_with_generate:
            raise NotImplementedError("`predict_with_generate` is not supported in KTransformers SFT yet.")
        elif finetuning_args.compute_accuracy:
            raise NotImplementedError("`compute_accuracy` is not supported in KTransformers SFT yet.")

    if training_args.predict_with_generate:
        metric_module["compute_metrics"] = ComputeSimilarity(tokenizer=tokenizer)
    elif finetuning_args.compute_accuracy:
        metric_module["compute_metrics"] = ComputeAccuracy()
        metric_module["preprocess_logits_for_metrics"] = eval_logit_processor

    # Keyword arguments for `model.generate`
    gen_kwargs = generating_arguments.to_dict(obey_generation_config=True)

    # Compatible with Transformers v4 and Transformers v5
    if is_transformers_version_greater_than("4.58.0"):
        extra_ids = getattr(tokenizer, "additional_special_tokens_ids", None)
        if not isinstance(extra_ids, list):
            extra_special_tokens = getattr(tokenizer, "_extra_special_tokens", [])
            string_tokens = [str(t) for t in extra_special_tokens]
            extra_ids = tokenizer.convert_tokens_to_ids(string_tokens)
        all_eos_ids = [tokenizer.eos_token_id] + [i for i in extra_ids if i != -1]
        unique_eos_ids = list(dict.fromkeys(all_eos_ids))
        gen_kwargs["eos_token_id"] = unique_eos_ids
    else:
        gen_kwargs["eos_token_id"] = [tokenizer.eos_token_id] + tokenizer.additional_special_tokens_ids
    gen_kwargs["pad_token_id"] = tokenizer.pad_token_id

    # Build EMA callbacks if enabled
    if getattr(finetuning_args, "use_lora_ema", False):
        callbacks = list(callbacks) if callbacks is not None else []
        callbacks.append(LoraEmaCallback(finetuning_args))
    if getattr(finetuning_args, "use_full_ema", False):
        callbacks = list(callbacks) if callbacks is not None else []
        callbacks.append(FullEmaCallback(finetuning_args))

    trainer = CoMTTrainer(
        anchor_supervisor=anchor_supervisor if finetuning_args.enable_anchor_tokens else None,
        visual_token_bridge=visual_token_bridge,
        model=model,
        args=training_args,
        finetuning_args=finetuning_args,
        data_collator=data_collator,
        callbacks=callbacks,
        gen_kwargs=gen_kwargs,
        train_dataset=primary_train_dataset,
        **tokenizer_module,
        **metric_module,
    )

    additional_target = getattr(finetuning_args, "additional_target", None) or []
    if isinstance(additional_target, str):
        additional_target_set = {token.strip() for token in additional_target.split(",") if token.strip()}
    else:
        additional_target_set = {str(token).strip() for token in additional_target if str(token).strip()}

    if "lm_head" in additional_target_set:
        if hasattr(model, "config"):
            try:
                model.config.tie_word_embeddings = False
            except Exception:
                pass
        logger.info_rank0(
            "Skipping `model.tie_weights()` because `lm_head` is in `additional_target`; "
            "embed_tokens and lm_head will be trained independently."
        )
    else:
        model.tie_weights()
    train_result = trainer.train(resume_from_checkpoint=training_args.resume_from_checkpoint)
    trainer.log_metrics("train", train_result.metrics)
    trainer.save_metrics("train", train_result.metrics)
    trainer.save_state()

    trainer.save_model()

    # Create model card
    create_modelcard_and_push(trainer, model_args, data_args, training_args, finetuning_args)
