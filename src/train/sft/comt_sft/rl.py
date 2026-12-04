# Copyright 2025 the LlamaFactory team.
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

"""v0-rl-v80: GRPO/GSPO reinforcement learning on top of a v80 SFT model.

Design (see CoMTTrainer.training_step dispatch):
  * Rollout is done with the PLAIN LM generate path (grounding pad / <point> tokens are emitted
    as ordinary tokens; the anchor supervisor is NOT run at sampling time -> fast, vLLM-able).
  * The training update re-forwards each sampled sequence WITH output_hidden_states=True, then:
      - policy-gradient term (GSPO seq-level or GRPO token-level ratio) replaces the SFT text-CE,
      - the SAME grounding aux losses fire via trainer._grounding_aux_loss (global DINO every step),
      - a KL-to-frozen-SFT-reference penalty guards against drift.

This module deliberately isolates all RL logic; when finetuning_args.rl_enable is False none of it
is imported, so the SFT trainer is completely unaffected.

INTEGRATION POINTS that require a GPU smoke on the real data pipeline to finalize are marked
`# SMOKE:` — the multimodal generate kwargs, the RL data schema, and the reward field names depend
on the CoMT collator / dataset_info entry for the RL set.
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING, Any, Optional

import torch
import torch.nn.functional as F

from llamafactory.extras import logging

if TYPE_CHECKING:
    from .trainer import CoMTTrainer

logger = logging.get_logger(__name__)


def _tok(trainer: "CoMTTrainer"):
    """Resolve the underlying tokenizer (processing_class may be a Qwen3VL Processor wrapper)."""
    proc = trainer.processing_class
    return getattr(proc, "tokenizer", proc)


# --------------------------------------------------------------------------- #
# Reward router (task-routed verifiers; ports the Vero reward taxonomy)
# --------------------------------------------------------------------------- #
_BOXED = re.compile(r"\\boxed\{([^}]*)\}")
_NUM = re.compile(r"-?\d+(?:\.\d+)?")
_MCQ = re.compile(r"\b([A-E])\b")


def _extract_answer(text: str) -> str:
    """Pull the final answer span from a completion (\\boxed{...} > 'Answer:' > last line)."""
    m = _BOXED.findall(text)
    if m:
        return m[-1].strip()
    if "Answer:" in text:
        tail = text.rsplit("Answer:", 1)[-1].strip().splitlines()
        return tail[0].strip() if tail else ""
    return text.strip().splitlines()[-1].strip() if text.strip() else ""


def _reward_numeric(pred: str, gt: str, tol: float = 1e-3) -> float:
    pn, gn = _NUM.findall(pred), _NUM.findall(gt)
    if not pn or not gn:
        return 0.0
    try:
        return 1.0 if abs(float(pn[-1]) - float(gn[-1])) <= tol * max(1.0, abs(float(gn[-1]))) else 0.0
    except ValueError:
        return 0.0


def _reward_mcq(pred: str, gt: str) -> float:
    pm, gm = _MCQ.findall(pred.upper()), _MCQ.findall(gt.upper())
    return 1.0 if pm and gm and pm[-1] == gm[0] else 0.0


def _reward_exact(pred: str, gt: str) -> float:
    return 1.0 if pred.strip().lower() == gt.strip().lower() else 0.0


def _parse_box(s: str) -> Optional[list[float]]:
    nums = [float(x) for x in _NUM.findall(s)]
    return nums[:4] if len(nums) >= 4 else None


def _reward_bbox(pred: str, gt: str, thr: float = 0.5) -> float:
    pb, gb = _parse_box(pred), _parse_box(gt)
    if pb is None or gb is None:
        return 0.0
    ax0, ay0, ax1, ay1 = pb
    bx0, by0, bx1, by1 = gb
    ix0, iy0 = max(ax0, bx0), max(ay0, by0)
    ix1, iy1 = min(ax1, bx1), min(ay1, by1)
    iw, ih = max(0.0, ix1 - ix0), max(0.0, iy1 - iy0)
    inter = iw * ih
    ua = max(0.0, ax1 - ax0) * max(0.0, ay1 - ay0)
    ub = max(0.0, bx1 - bx0) * max(0.0, by1 - by0)
    union = ua + ub - inter
    return 1.0 if union > 0 and inter / union >= thr else 0.0


_ROUTES = {
    "numeric": _reward_numeric,
    "counting": _reward_numeric,
    "stem": _reward_numeric,
    "mcq": _reward_mcq,
    "knowledge": _reward_mcq,
    "bbox": _reward_bbox,
    "grounding": _reward_bbox,
    "exact": _reward_exact,
    "ocr": _reward_exact,
}


def route_reward(completion: str, gt: str, task: str) -> float:
    """Task-routed rule-based reward in [0, 1]. Open-ended tasks (task='open') return 0 here;
    wire an LLM judge in if needed (Vero uses Qwen3.5-27B as default judge)."""
    fn = _ROUTES.get((task or "").lower())
    if fn is None:
        return 0.0  # SMOKE: unknown task -> extend _ROUTES / add judge for 'open'
    return float(fn(_extract_answer(completion), gt))


# --------------------------------------------------------------------------- #
# Core GRPO/GSPO helpers
# --------------------------------------------------------------------------- #
def _token_logprobs(logits: torch.Tensor, sequences: torch.Tensor, chunk: int = 512) -> torch.Tensor:
    """Per-token log p(token_t | <t). Returns [B, T-1] aligned to sequences[:, 1:].

    Chunked over the sequence dim so we never materialize a full [B, T, V] fp32 tensor
    (with a ~150k vocab that alloc is tens of GB and OOMs). Peak fp32 is [B, chunk, V].
    """
    lg = logits[:, :-1, :]
    tgt = sequences[:, 1:]
    out = []
    for s in range(0, lg.shape[1], chunk):
        c = lg[:, s:s + chunk, :].float()
        lp = F.log_softmax(c, dim=-1)
        out.append(lp.gather(-1, tgt[:, s:s + chunk].unsqueeze(-1)).squeeze(-1))
    return torch.cat(out, dim=1)


def _group_advantages(rewards: torch.Tensor, group_size: int, eps: float = 1e-6) -> torch.Tensor:
    """GRPO/GSPO group-normalized advantage: (r - mean_g) / (std_g + eps), flattened back."""
    r = rewards.view(-1, group_size)
    a = (r - r.mean(dim=1, keepdim=True)) / (r.std(dim=1, keepdim=True) + eps)
    return a.view(-1)


def _repeat_group(inputs: dict, g: int) -> dict:
    """Repeat every prompt in the batch G times along dim 0 (interleaved) for group sampling."""
    out = {}
    for k, v in inputs.items():
        if torch.is_tensor(v):
            out[k] = v.repeat_interleave(g, dim=0)
        elif isinstance(v, (list, tuple)):
            out[k] = [x for x in v for _ in range(g)]
        else:
            out[k] = v
    return out


# --------------------------------------------------------------------------- #
# Rollout + reference forward
# --------------------------------------------------------------------------- #
def _generate(trainer: "CoMTTrainer", model, batch: dict) -> torch.Tensor:
    """Sample completions with the plain LM path (no anchor supervisor)."""
    fa = trainer.finetuning_args
    unwrapped = trainer.accelerator.unwrap_model(model)
    # SMOKE: confirm the exact multimodal generate kwargs for the CoMT Qwen wrapper
    # (input_ids/attention_mask + pixel_values/image_grid_thw, or an `images` field).
    gen_kwargs = {k: batch[k] for k in ("input_ids", "attention_mask", "pixel_values",
                                        "image_grid_thw", "video_grid_thw") if k in batch}
    # Rollout MUST run in eval + KV-cache mode. During training the model is in train() with
    # gradient checkpointing enabled, which forces use_cache=False -> Qwen-VL recomputes
    # get_rope_index every decode step and crashes (input_ids [B,1] vs full attention_mask).
    was_training = model.training
    gc_was_on = bool(getattr(unwrapped, "is_gradient_checkpointing", False))
    prev_use_cache = getattr(getattr(unwrapped, "config", None), "use_cache", None)
    model.eval()
    if gc_was_on:
        unwrapped.gradient_checkpointing_disable()
    if hasattr(unwrapped, "config"):
        unwrapped.config.use_cache = True
    try:
        with torch.no_grad():
            seqs = unwrapped.generate(
                **gen_kwargs,
                do_sample=True,
                temperature=float(fa.rl_temperature),
                top_p=float(fa.rl_top_p),
                max_new_tokens=int(fa.rl_max_new_tokens),
                pad_token_id=_tok(trainer).pad_token_id,
            )
    finally:
        if hasattr(unwrapped, "config") and prev_use_cache is not None:
            unwrapped.config.use_cache = prev_use_cache
        if gc_was_on:
            unwrapped.gradient_checkpointing_enable()
        if was_training:
            model.train()
    return seqs  # [B*G, prompt_len + gen_len]


def _completion_mask(sequences: torch.Tensor, prompt_len: int, pad_id: int) -> torch.Tensor:
    """1.0 on generated (completion) tokens, 0.0 on prompt + padding. Aligned to [:, 1:]."""
    B, T = sequences.shape
    idx = torch.arange(T, device=sequences.device).unsqueeze(0)
    is_completion = idx >= prompt_len
    not_pad = sequences != pad_id
    mask = (is_completion & not_pad).float()
    return mask[:, 1:]


def _forward_with_supervisor(trainer: "CoMTTrainer", model, batch: dict, sequences: torch.Tensor):
    """Full forward over sampled sequences: returns (logits, anchor_out).

    Mirrors the compute_loss forward + anchor-supervisor call so the grounding aux losses are
    computed on the RL trajectory. Grounding GT (DINO field, SAM masks) is per-IMAGE and carried
    in `batch`, so it is available regardless of what the policy generated.
    """
    attn = (sequences != _tok(trainer).pad_token_id).long()
    fwd = {"input_ids": sequences, "attention_mask": attn}
    for k in ("pixel_values", "image_grid_thw", "video_grid_thw"):
        if k in batch:
            fwd[k] = batch[k]
    outputs = model(**fwd, output_hidden_states=True)

    anchor_out = None
    if trainer.anchor_supervisor is not None and getattr(trainer.finetuning_args, "enable_anchor_tokens", False):
        anchor_out = trainer.anchor_supervisor(
            input_ids=sequences,
            hidden_states=outputs.hidden_states[-1],
            labels=None,  # RL: no teacher-forced label spans; global DINO loss is trajectory-agnostic
            images=batch.get("images"),
            sam3_segment_prompts=batch.get("sam3_segment_prompts"),
            sam3_precomputed_masks_file=batch.get("sam3_precomputed_masks_file"),
            export_visual_thoughts=False,
            export_back_projections=False,
        )
    return outputs, anchor_out


def _ref_logprobs(trainer: "CoMTTrainer", batch: dict, sequences: torch.Tensor) -> Optional[torch.Tensor]:
    ref = getattr(trainer, "_rl_ref_model", None)
    if ref is None:
        return None
    attn = (sequences != _tok(trainer).pad_token_id).long()
    fwd = {"input_ids": sequences, "attention_mask": attn}
    for k in ("pixel_values", "image_grid_thw", "video_grid_thw"):
        if k in batch:
            fwd[k] = batch[k]
    with torch.no_grad():
        out = ref(**fwd, output_hidden_states=False)
    return _token_logprobs(out.logits, sequences)


# --------------------------------------------------------------------------- #
# Entry point
# --------------------------------------------------------------------------- #
def rl_training_step(trainer: "CoMTTrainer", model, inputs: dict) -> torch.Tensor:
    fa = trainer.finetuning_args
    g = int(fa.rl_group_size)

    model.train()
    if trainer.anchor_supervisor is not None:
        trainer.anchor_supervisor.train()

    inputs = trainer._prepare_inputs(inputs)
    prompt_len = int(inputs["input_ids"].shape[1])

    # 1) group rollout ------------------------------------------------------- #
    # The batch must ALREADY be group-expanded (each prompt duplicated G times, arranged as
    # consecutive groups) by the RL collator/dataloader. Multimodal tensors (pixel_values keyed
    # by image_grid_thw) cannot be safely repeated at the tensor level, so expansion happens at
    # the record level upstream. For a pure text-only batch, callers may pre-expand with
    # _repeat_group(inputs, g). `g` here is used only for group-normalized advantage.
    batch = inputs
    sequences = _generate(trainer, model, batch)
    pad_id = _tok(trainer).pad_token_id
    comp_mask = _completion_mask(sequences, prompt_len, pad_id)  # [B*G, T-1]

    # 2) rewards -> group-normalized advantages ------------------------------ #
    texts = _tok(trainer).batch_decode(
        sequences[:, prompt_len:], skip_special_tokens=False
    )
    gts = batch.get("answer", [""] * len(texts))       # SMOKE: RL dataset must carry 'answer'
    tasks = batch.get("task", [""] * len(texts))       # SMOKE: ...and 'task'
    rewards = torch.tensor(
        [route_reward(t, gt, tk) for t, gt, tk in zip(texts, gts, tasks)],
        device=sequences.device, dtype=torch.float32,
    ) * float(fa.rl_reward_num_weight)
    adv = _group_advantages(rewards, g).unsqueeze(1)   # [B*G, 1]

    # 3) policy forward (+ grounding aux) ------------------------------------ #
    outputs, anchor_out = _forward_with_supervisor(trainer, model, batch, sequences)
    logp = _token_logprobs(outputs.logits, sequences)  # [B*G, T-1]

    # importance ratio vs the behavior policy (rollout was no_grad -> detached old logp)
    logp_old = logp.detach()
    if fa.rl_algo.lower() == "gspo":
        # sequence-level ratio: mean completion logp per sequence
        seq_logp = (logp * comp_mask).sum(1) / comp_mask.sum(1).clamp_min(1.0)
        seq_logp_old = (logp_old * comp_mask).sum(1) / comp_mask.sum(1).clamp_min(1.0)
        ratio = torch.exp(seq_logp - seq_logp_old).unsqueeze(1)  # [B*G,1]
        unclipped = ratio * adv
        clipped = ratio.clamp(1 - fa.rl_clip, 1 + fa.rl_clip) * adv
        pg_loss = -torch.min(unclipped, clipped).mean()
    else:  # grpo: token-level
        ratio = torch.exp(logp - logp_old)
        unclipped = ratio * adv
        clipped = ratio.clamp(1 - fa.rl_clip, 1 + fa.rl_clip) * adv
        pg_tok = -torch.min(unclipped, clipped)
        pg_loss = (pg_tok * comp_mask).sum() / comp_mask.sum().clamp_min(1.0)

    # 4) KL-to-reference (k3 estimator) -------------------------------------- #
    kl = pg_loss.new_zeros(())
    ref_logp = _ref_logprobs(trainer, batch, sequences)
    if ref_logp is not None and fa.rl_kl_coef > 0.0:
        diff = ref_logp - logp
        kl_tok = torch.exp(diff) - diff - 1.0  # k3, >= 0
        kl = (kl_tok * comp_mask).sum() / comp_mask.sum().clamp_min(1.0)

    # 5) grounding aux (reuses the exact SFT grounding objectives) ----------- #
    aux = pg_loss.new_zeros(())
    if anchor_out is not None:
        aux = trainer._grounding_aux_loss(anchor_out, pg_loss)
        if bool(fa.rl_global_dino_always):
            # ensure the global DINO term is present every step even if _grounding_aux_loss's
            # weight is 0 in this config (belt-and-suspenders for the anti-hack anchor)
            dino = anchor_out.get("dino_loss", None)
            if dino is not None and float(getattr(fa, "anchor_dino_weight", 0.0)) == 0.0:
                aux = aux + dino

    loss = pg_loss + float(fa.rl_kl_coef) * kl + aux

    # 6) backward (reuse SFT grad masking + anchor clip) --------------------- #
    if trainer.args.gradient_accumulation_steps > 1:
        loss = loss / trainer.args.gradient_accumulation_steps
    trainer.accelerator.backward(loss)
    trainer._apply_new_token_grad_mask_(model)
    if trainer.anchor_supervisor is not None:
        max_norm = float(getattr(trainer.args, "max_grad_norm", 0.0) or 0.0)
        if max_norm > 0.0:
            torch.nn.utils.clip_grad_norm_(trainer.anchor_supervisor.parameters(), max_norm)

    if trainer.state.global_step % max(1, int(getattr(trainer.args, "logging_steps", 10))) == 0:
        logger.info_rank0(
            f"[v0-rl-v80] step={trainer.state.global_step} reward={rewards.mean().item():.3f} "
            f"pg={pg_loss.item():.4f} kl={kl.item():.4f} aux={float(aux):.4f}"
        )

    return loss.detach()
