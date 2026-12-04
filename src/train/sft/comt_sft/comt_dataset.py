import json
import os
import re
from typing import Dict

import numpy as np
import torch
from torch.utils.data import Dataset

SAM_START_TOKEN = "<|sam_start|>"
SAM_END_TOKEN = "<|sam_end|>"
SAM_PAD_TOKEN = "<|sam_pad|>"
# v86: a span that found nothing closes on <|sam_empty|> instead of <|sam_end|> and carries no mask.
SAM_EMPTY_TOKEN = "<|sam_empty|>"
DEPTH_START_TOKEN = "<|depth_start|>"
DEPTH_END_TOKEN = "<|depth_end|>"
DEPTH_PAD_TOKEN = "<|depth_pad|>"
DINO_START_TOKEN = "<|dino_start|>"
DINO_END_TOKEN = "<|dino_end|>"
DINO_PAD_TOKEN = "<|dino_pad|>"
# v50 GLOBAL GIST tokens (whole-image summary read by the bottleneck's gist channel)
GDINO_START_TOKEN = "<|gdino_start|>"
GDINO_END_TOKEN = "<|gdino_end|>"
GDINO_PAD_TOKEN = "<|gdino_pad|>"
GDEPTH_START_TOKEN = "<|gdepth_start|>"
GDEPTH_END_TOKEN = "<|gdepth_end|>"
GDEPTH_PAD_TOKEN = "<|gdepth_pad|>"
VISUAL_TOKEN = "<|visual_token|>"
DEFAULT_SAM_TASK_TOKEN_COUNT = 4
DEFAULT_DEPTH_TASK_TOKEN_COUNT = 4
DEFAULT_DINO_TASK_TOKEN_COUNT = 4
DEFAULT_GDINO_TOKEN_COUNT = 4
DEFAULT_GDEPTH_TOKEN_COUNT = 4
# `<seg_obj>` is the counting-instance grounding marker used by the new
# TallyQA pipeline. Keep legacy aliases for older datasets.
SAM_TASK_TOKENS = ("<segment>", "<segmentation>", "<seg_obj>", "<sam>", "<sam3>")
LEGACY_TOKEN_COUNT_FIELDS = (
    "token_counts",
    "sam3_token_counts_per_object",
    "sam_token_counts_per_object",
    "sam3_token_counts",
    "sam_token_counts",
)
SAM_TASK_TOKEN_PATTERN = re.compile(
    "|".join(re.escape(token) for token in sorted(SAM_TASK_TOKENS, key=len, reverse=True))
)
SAM_SPAN_PATTERN = re.compile(
    re.escape(SAM_START_TOKEN) + r"(.*?)" + re.escape(SAM_END_TOKEN), flags=re.DOTALL
)
DEPTH_SPAN_PATTERN = re.compile(
    re.escape(DEPTH_START_TOKEN) + r"(.*?)" + re.escape(DEPTH_END_TOKEN), flags=re.DOTALL
)
# Trailing text owned by a per-object SAM span when append_visual_tokens / dino spans are on:
# optional VT carriers, then optionally the object's dedicated DINO span + its VT carriers.
# Used by _drop_extra_sam_anchor_groups so dropping a SAM span also drops its DINO sidecar
# (an orphan DINO span would break the 1:1 SAM-group <-> DINO-span alignment).
SAM_SPAN_TAIL_PATTERN = re.compile(
    r"(?:" + re.escape(VISUAL_TOKEN) + r")*"
    + r"(?:" + re.escape(DINO_START_TOKEN) + r".*?" + re.escape(DINO_END_TOKEN)
    + r"(?:" + re.escape(VISUAL_TOKEN) + r")*)?",
    flags=re.DOTALL,
)

TOKEN_TO_SPECIAL_SPAN = {
    "<segment>": SAM_START_TOKEN + SAM_PAD_TOKEN * DEFAULT_SAM_TASK_TOKEN_COUNT + SAM_END_TOKEN,
    "<segmentation>": SAM_START_TOKEN + SAM_PAD_TOKEN * DEFAULT_SAM_TASK_TOKEN_COUNT + SAM_END_TOKEN,
    "<seg_obj>": SAM_START_TOKEN + SAM_PAD_TOKEN * DEFAULT_SAM_TASK_TOKEN_COUNT + SAM_END_TOKEN,
    "<sam>": SAM_START_TOKEN + SAM_PAD_TOKEN * DEFAULT_SAM_TASK_TOKEN_COUNT + SAM_END_TOKEN,
    "<sam3>": SAM_START_TOKEN + SAM_PAD_TOKEN * DEFAULT_SAM_TASK_TOKEN_COUNT + SAM_END_TOKEN,
    "<depth>": DEPTH_START_TOKEN + DEPTH_PAD_TOKEN * DEFAULT_DEPTH_TASK_TOKEN_COUNT + DEPTH_END_TOKEN,
    # v50: per-object DINO localization span + global gist spans
    "<dino>": DINO_START_TOKEN + DINO_PAD_TOKEN * DEFAULT_DINO_TASK_TOKEN_COUNT + DINO_END_TOKEN,
    "<gdino>": GDINO_START_TOKEN + GDINO_PAD_TOKEN * DEFAULT_GDINO_TOKEN_COUNT + GDINO_END_TOKEN,
    "<gdepth>": GDEPTH_START_TOKEN + GDEPTH_PAD_TOKEN * DEFAULT_GDEPTH_TOKEN_COUNT + GDEPTH_END_TOKEN,
}


def build_sam_span(sam_pad_count: int, append_visual_tokens: bool = False):
    sam_pad_count = max(0, int(sam_pad_count))
    span = SAM_START_TOKEN + (SAM_PAD_TOKEN * sam_pad_count) + SAM_END_TOKEN
    if append_visual_tokens and sam_pad_count > 0:
        span += VISUAL_TOKEN * sam_pad_count
    return span


def build_depth_span(depth_pad_count: int, append_visual_tokens: bool = False):
    depth_pad_count = max(0, int(depth_pad_count))
    span = DEPTH_START_TOKEN + (DEPTH_PAD_TOKEN * depth_pad_count) + DEPTH_END_TOKEN
    if append_visual_tokens and depth_pad_count > 0:
        span += VISUAL_TOKEN * depth_pad_count
    return span


def build_dino_span(dino_pad_count: int, append_visual_tokens: bool = False):
    dino_pad_count = max(0, int(dino_pad_count))
    span = DINO_START_TOKEN + (DINO_PAD_TOKEN * dino_pad_count) + DINO_END_TOKEN
    if append_visual_tokens and dino_pad_count > 0:
        span += VISUAL_TOKEN * dino_pad_count
    return span


def get_visual_code_token_width(codebook_size: int) -> int:
    if int(codebook_size) < 1:
        raise ValueError("`codebook_size` must be >= 1.")
    return max(3, len(str(int(codebook_size) - 1)))


def format_visual_code_token(code_id: int, *, codebook_size: int, prefix: str = "vcode") -> str:
    prefix = str(prefix).strip().lower()
    if prefix == "":
        raise ValueError("`prefix` must be non-empty.")
    if int(code_id) < 0 or int(code_id) >= int(codebook_size):
        raise ValueError(f"`code_id` must be in [0, {int(codebook_size) - 1}], got {code_id}.")
    width = get_visual_code_token_width(int(codebook_size))
    return f"<|{prefix}_{int(code_id):0{width}d}|>"


def _normalize_depth_code_groups(depth_code_ids, *, tokens_per_group: int) -> list[list[int]]:
    tokens_per_group = max(1, int(tokens_per_group))
    if depth_code_ids is None:
        return []
    if isinstance(depth_code_ids, (int, np.integer)):
        return [[int(depth_code_ids)]]
    if isinstance(depth_code_ids, (list, tuple)):
        if len(depth_code_ids) == 0:
            return []
        if all(not isinstance(item, (list, tuple)) for item in depth_code_ids):
            flat_ids = [int(item) for item in depth_code_ids]
            if tokens_per_group == 1:
                return [[code_id] for code_id in flat_ids]
            if len(flat_ids) % tokens_per_group != 0:
                raise ValueError(
                    f"`depth_code_ids` length {len(flat_ids)} is not divisible by `tokens_per_group={tokens_per_group}`."
                )
            return [
                flat_ids[start : start + tokens_per_group]
                for start in range(0, len(flat_ids), tokens_per_group)
            ]

        groups: list[list[int]] = []
        for group in depth_code_ids:
            if isinstance(group, (list, tuple)):
                groups.append([int(item) for item in group])
            else:
                groups.append([int(group)])
        return groups

    raise TypeError(f"Unsupported `depth_code_ids` type: {type(depth_code_ids).__name__}.")


def build_depth_code_span(
    code_ids: list[int],
    *,
    codebook_size: int,
    code_token_prefix: str = "vcode",
    keep_anchor_pad: bool = True,
    depth_pad_count: int = DEFAULT_DEPTH_TASK_TOKEN_COUNT,
) -> str:
    body_parts: list[str] = []
    if keep_anchor_pad:
        body_parts.append(DEPTH_PAD_TOKEN * max(1, int(depth_pad_count)))
    body_parts.extend(
        format_visual_code_token(code_id, codebook_size=codebook_size, prefix=code_token_prefix)
        for code_id in code_ids
    )
    return DEPTH_START_TOKEN + "".join(body_parts) + DEPTH_END_TOKEN


def build_sam_code_span(
    code_ids: list[int],
    *,
    codebook_size: int,
    code_token_prefix: str = "scode",
) -> str:
    """Build a SAM span containing only discrete code tokens — no <|sam_pad|> tokens.
    Used for stage-2 training so the SAM branch is fully disabled and gradients flow
    only through the autoregressive code prediction loss."""
    body = "".join(
        format_visual_code_token(code_id, codebook_size=codebook_size, prefix=code_token_prefix)
        for code_id in code_ids
    )
    return SAM_START_TOKEN + body + SAM_END_TOKEN


def replace_sam_anchor_spans_with_code_spans(
    text: str,
    sam_code_ids,
    *,
    codebook_size: int,
    code_token_prefix: str = "scode",
    tokens_per_group: int = 4,
) -> str:
    """Replace every <|sam_start|>...<|sam_end|> span with code-only spans.
    <|sam_pad|> tokens are deliberately omitted so the SAM branch receives no hidden
    states in stage-2 — the codebook cannot drift, and extracted code labels stay valid."""
    if not isinstance(text, str) or text == "":
        return text

    code_groups = _normalize_depth_code_groups(sam_code_ids, tokens_per_group=tokens_per_group)
    if len(code_groups) == 0:
        return text

    group_index = 0

    def _replace_span(_match):
        nonlocal group_index
        if group_index >= len(code_groups):
            return _match.group(0)
        replacement = build_sam_code_span(
            code_groups[group_index],
            codebook_size=codebook_size,
            code_token_prefix=code_token_prefix,
        )
        group_index += 1
        return replacement

    return SAM_SPAN_PATTERN.sub(_replace_span, text)


def replace_depth_anchor_spans_with_code_spans(
    text: str,
    depth_code_ids,
    *,
    codebook_size: int,
    code_token_prefix: str = "vcode",
    tokens_per_group: int = 1,
    keep_anchor_pad: bool = True,
) -> str:
    if not isinstance(text, str) or text == "":
        return text

    code_groups = _normalize_depth_code_groups(depth_code_ids, tokens_per_group=tokens_per_group)
    if len(code_groups) == 0:
        return text

    group_index = 0

    def _replace_span(_match):
        nonlocal group_index
        if group_index >= len(code_groups):
            return _match.group(0)
        original_body = _match.group(1)
        depth_pad_count = max(1, int(original_body.count(DEPTH_PAD_TOKEN))) if keep_anchor_pad else 0
        replacement = build_depth_code_span(
            code_groups[group_index],
            codebook_size=codebook_size,
            code_token_prefix=code_token_prefix,
            keep_anchor_pad=keep_anchor_pad,
            depth_pad_count=depth_pad_count,
        )
        group_index += 1
        return replacement

    return DEPTH_SPAN_PATTERN.sub(_replace_span, text)

def replace_task_tokens_with_anchor_spans(text, sam_tokens_per_mask=DEFAULT_SAM_TASK_TOKEN_COUNT):
    sam_anchor_span = build_sam_span(max(1, int(sam_tokens_per_mask)))
    for token in SAM_TASK_TOKENS:
        text = text.replace(token, sam_anchor_span)
    for token, anchor_span in TOKEN_TO_SPECIAL_SPAN.items():
        if token in SAM_TASK_TOKENS:
            continue
        text = text.replace(token, anchor_span)
    return text


def replace_task_tokens_with_dynamic_anchor_spans(
    text,
    sam_counts,
    min_sam_tokens=1,
    allow_zero_tokens=False,
    sam_anchor_unit_span_per_mask=False,
    sam_tokens_per_mask=4,
    append_visual_tokens=False,
    append_dino_span=False,
    dino_tokens_per_mask=DEFAULT_DINO_TASK_TOKEN_COUNT,
):
    if text is None:
        return text

    min_lower_bound = 0 if allow_zero_tokens else 1
    min_sam_tokens = max(min_lower_bound, int(min_sam_tokens))
    sam_tokens_per_mask = max(1, int(sam_tokens_per_mask))

    if isinstance(sam_counts, (int, float)):
        sam_counts = [int(sam_counts)]
    elif not isinstance(sam_counts, (list, tuple)):
        sam_counts = []
    else:
        sam_counts = [int(x) for x in sam_counts if x is not None]

    sam_counts = [max(min_sam_tokens, int(x)) for x in sam_counts] or [min_sam_tokens]

    for token, anchor_span in TOKEN_TO_SPECIAL_SPAN.items():
        if token not in SAM_TASK_TOKENS:
            text = text.replace(token, anchor_span)

    sam_pattern = re.compile("|".join(re.escape(token) for token in sorted(SAM_TASK_TOKENS, key=len, reverse=True)))
    sam_idx = 0

    def _replace_sam(_match):
        nonlocal sam_idx
        sam_n = sam_counts[min(sam_idx, len(sam_counts) - 1)]
        sam_idx += 1
        if sam_n <= 0:
            return ""
        if not sam_anchor_unit_span_per_mask:
            span = build_sam_span(sam_n * sam_tokens_per_mask, append_visual_tokens=append_visual_tokens)
            if append_dino_span:
                span += build_dino_span(dino_tokens_per_mask, append_visual_tokens=append_visual_tokens)
            return span

        # One SAM span per mask; with append_dino_span each object also gets a dedicated DINO
        # span (own pad latents) right after its SAM span -> 1:1 aligned by sequence order.
        unit = build_sam_span(sam_tokens_per_mask, append_visual_tokens=append_visual_tokens)
        if append_dino_span:
            unit += build_dino_span(dino_tokens_per_mask, append_visual_tokens=append_visual_tokens)
        return unit * int(sam_n)

    return sam_pattern.sub(_replace_sam, text)
    

def normalize_anchor_model_ids(anchor_model_id):
    if anchor_model_id is None:
        return []
    if isinstance(anchor_model_id, str):
        return [item.strip() for item in anchor_model_id.split(",") if item.strip()]
    return list(anchor_model_id)


def get_anchor_token(anchor_model_id):
    anchor_tokens = []
    for anchor_model in normalize_anchor_model_ids(anchor_model_id):
        anchor_key = anchor_model.lower()
        if anchor_key == "sam3":
            anchor_tokens.append(SAM_PAD_TOKEN)
        elif anchor_key == "depth":
            anchor_tokens.append(DEPTH_PAD_TOKEN)
        elif anchor_key:
            raise ValueError(
                f"Unsupported anchor model/token `{anchor_model}`. "
                "Only `sam3` and `depth` are supported."
            )
    return anchor_tokens
    

class CoMTDataset(Dataset):
    """Dataset for supervised fine-tuning."""

    def __init__(
        self,
        data_path: str | list,
        model_args,
        data_args,
        training_args,
        finetuning_args,
        model_id,
        comt_stage,
        padding=True,
        random_seed=42,
        shuffle=True,
    ):
        super(CoMTDataset, self).__init__()
        if isinstance(data_path, str):
            list_data_dict = json.load(open(data_path, "r"))
            self._dataset_root = os.path.dirname(os.path.abspath(data_path))
        else:
            # rows already loaded by llamafactory's loader: relative paths are taken from `media_dir` (COMT_SFT_DATA)
            list_data_dict = data_path
            media_dir = getattr(data_args, "media_dir", None)
            self._dataset_root = os.path.abspath(media_dir) if media_dir and os.path.isdir(media_dir) else os.getcwd()
        # image paths may be relative to that root (the released data); mask files are resolved the same way below
        for sample in list_data_dict:
            imgs = sample.get("image")
            if isinstance(imgs, str):
                imgs = [imgs]
            if isinstance(imgs, list):
                sample["image"] = [
                    p if (not isinstance(p, str) or os.path.isabs(p)) else os.path.join(self._dataset_root, p)
                    for p in imgs
                ]

        self.model_id = model_id
        self.list_data_dict = list_data_dict
        self.data_args = data_args
        self.padding = padding
        self.image_min_pixel = model_args.image_min_pixels
        self.image_max_pixel = model_args.image_max_pixels
        self.image_resized_w = None
        self.image_resized_h = None
        self.video_min_pixel = model_args.video_min_pixels
        self.video_max_pixel = model_args.video_max_pixels
        self.fps = model_args.video_fps
        self.anchor_model_id = finetuning_args.anchor_model_id
        self.anchor_tokens = get_anchor_token(finetuning_args.anchor_model_id)
        self.enable_sam_dynamic_tokens = SAM_PAD_TOKEN in self.anchor_tokens
        self.sam_dynamic_min_tokens = max(1, int(getattr(finetuning_args, "sam_dynamic_min_tokens", 1)))
        self.sam_dynamic_max_tokens = max(
            self.sam_dynamic_min_tokens, int(getattr(finetuning_args, "sam_dynamic_max_tokens", 32))
        )
        self.sam_dynamic_one_token_per_object = bool(
            getattr(finetuning_args, "sam_dynamic_one_token_per_object", False)
        )
        self.sam_anchor_unit_span_per_mask = bool(
            getattr(finetuning_args, "sam_anchor_unit_span_per_mask", True)
        )
        self.sam_tokens_per_mask = max(1, int(getattr(finetuning_args, "sam_tokens_per_mask", 4)))
        self.sam_allow_zero_tokens = bool(getattr(finetuning_args, "sam_allow_zero_tokens", False))
        self.sam_alignment_check = bool(getattr(finetuning_args, "sam_alignment_check", True))
        self.sam_alignment_check_strict = bool(getattr(finetuning_args, "sam_alignment_check_strict", True))
        self.sam_drop_extra_anchor_groups = bool(getattr(finetuning_args, "sam_drop_extra_anchor_groups", True))
        self.sam_drop_extra_anchor_groups_warn_limit = max(
            0, int(getattr(finetuning_args, "sam_drop_extra_anchor_groups_warn_limit", 50))
        )
        self._sam_drop_extra_anchor_groups_warned = 0
        self.sam_ignore_legacy_token_counts_warn_limit = 20
        self._sam_ignore_legacy_token_counts_warned = 0
        self.sam3_max_masks_per_object = max(1, int(getattr(finetuning_args, "sam3_max_masks_per_object", 8)))
        self.sam_precomputed_masks_required = bool(getattr(finetuning_args, "sam_precomputed_masks_required", False))
        self.enable_visual_token_append = bool(getattr(finetuning_args, "enable_visual_token_append", False))
        # Approach A: emit a dedicated per-object DINO span (own pad latents) after each SAM span.
        self.enable_dino_span = bool(getattr(finetuning_args, "enable_dino_span", False))
        self.dino_tokens_per_mask = max(1, int(getattr(finetuning_args, "dino_tokens_per_mask", DEFAULT_DINO_TASK_TOKEN_COUNT)))
        self.enable_visual_code_prediction = bool(getattr(finetuning_args, "enable_visual_code_prediction", False))
        self.visual_codebook_size = max(1, int(getattr(finetuning_args, "visual_codebook_size", 128)))
        self.visual_code_token_prefix = str(getattr(finetuning_args, "visual_code_token_prefix", "vcode")).strip().lower()
        self.depth_code_tokens_per_group = max(1, int(getattr(finetuning_args, "depth_code_tokens_per_group", 1)))
        self.depth_code_field = str(getattr(finetuning_args, "depth_code_field", "depth_code_ids")).strip()
        self.visual_code_keep_anchor_pad = bool(getattr(finetuning_args, "visual_code_keep_anchor_pad", True))
        self.enable_sam_code_prediction = bool(getattr(finetuning_args, "enable_sam_code_prediction", False))
        self.sam_codebook_size = max(1, int(getattr(finetuning_args, "sam_codebook_size", 128)))
        self.sam_code_token_prefix = str(getattr(finetuning_args, "sam_code_token_prefix", "scode")).strip().lower()
        self.sam_code_tokens_per_group = max(1, int(getattr(finetuning_args, "sam_code_tokens_per_group", 4)))
        self.sam_code_field = str(getattr(finetuning_args, "sam_code_field", "sam_code_ids")).strip()
        _ = training_args
        _ = comt_stage
        self.list_data_dict = list_data_dict
        
        # for shuffle
        self.rng = np.random.default_rng(seed=random_seed)
        
        if shuffle:
            self.rng.shuffle(self.list_data_dict)
        
    def __len__(self):
        return len(self.list_data_dict)

    def _flatten_prompt_text(self, prompt):
        if prompt is None:
            return None
        if isinstance(prompt, str):
            prompt = prompt.strip()
            return prompt if prompt else None
        prompt = str(prompt).strip()
        return prompt if prompt else None

    def _collect_prompt_texts(self, prompt):
        if prompt is None:
            return []
        if isinstance(prompt, (list, tuple)):
            texts = []
            for item in prompt:
                texts.extend(self._collect_prompt_texts(item))
            uniq = []
            seen = set()
            for t in texts:
                k = t.lower()
                if k in seen:
                    continue
                seen.add(k)
                uniq.append(t)
            return uniq
        text = self._flatten_prompt_text(prompt)
        return [text] if text else []

    def _collect_prompt_texts_keep_order(self, prompt):
        if prompt is None:
            return []
        if isinstance(prompt, (list, tuple)):
            texts = []
            for item in prompt:
                texts.extend(self._collect_prompt_texts_keep_order(item))
            return texts
        text = self._flatten_prompt_text(prompt)
        return [text] if text else []

    def _resolve_segment_prompts(self, sources, fallback_prompts, expected_count):
        prompt_fields = (
            "sam3_segmentation_prompts",
            "sam3_objects",
            "sam3_prompts_v2",
            "sam3_text_prompts",
            "sam3_prompts",
            "sam_text_prompts",
            "text_prompt",
            "objects",
            "object_prompts",
        )

        prompt_values = None
        for field in prompt_fields:
            value = sources.get(field)
            if value is None:
                continue
            prompt_values = value
            break
        if prompt_values is None:
            prompt_values = fallback_prompts

        prompts = self._collect_prompt_texts_keep_order(prompt_values)
        expected_count = max(0, int(expected_count))
        if expected_count == 0:
            return []
        if len(prompts) >= expected_count:
            return prompts[:expected_count]
        if len(prompts) == 0:
            return ["object"] * expected_count
        return prompts + [prompts[-1]] * (expected_count - len(prompts))

    def _infer_expected_segment_marker_count(self, exact_sequence):
        normalized = self._normalize_exact_sam_sequence(exact_sequence)
        if normalized is None:
            return None
        return len(normalized)

    def _infer_expected_segment_count_fallback(
        self,
        sources,
        sam3_text_prompts,
        sam3_exact_tokens_per_image,
        assistant_text,
        num_image_files,
    ):
        prompt_fields = (
            "sam3_segmentation_prompts",
            "sam3_objects",
            "sam3_prompts_v2",
            "sam3_text_prompts",
            "sam3_prompts",
            "sam_text_prompts",
            "text_prompt",
            "objects",
            "object_prompts",
        )

        for field in prompt_fields:
            value = sources.get(field)
            if value is None:
                continue
            prompt_count = len(self._collect_prompt_texts_keep_order(value))
            if prompt_count > 0:
                return int(prompt_count)

        fallback_prompt_count = len(self._collect_prompt_texts_keep_order(sam3_text_prompts))
        if fallback_prompt_count > 0:
            return int(fallback_prompt_count)

        per_image_counts = self._normalize_exact_sam_counts(sam3_exact_tokens_per_image, num_image_files)
        if per_image_counts is not None and len(per_image_counts) > 0:
            return int(sum(int(x) for x in per_image_counts))

        if isinstance(assistant_text, str):
            marker_count = len(SAM_TASK_TOKEN_PATTERN.findall(assistant_text))
            if marker_count > 0:
                return int(marker_count)

        return 0

    def _build_segment_binding_sentence(self, prompts):
        if len(prompts) == 0:
            return ""
        grounded_terms = [f"{prompt} <segment>" for prompt in prompts]
        if len(grounded_terms) == 1:
            return f"Grounding object: {grounded_terms[0]}."
        return "Grounding objects: " + ", ".join(grounded_terms[:-1]) + f", and {grounded_terms[-1]}."

    def _enforce_reasoning_segment_tokens(self, text, expected_count, prompts):
        if not isinstance(text, str) or text == "":
            return text
        if expected_count is None:
            return SAM_TASK_TOKEN_PATTERN.sub("<segment>", text)

        text = SAM_TASK_TOKEN_PATTERN.sub("<segment>", text)
        expected_count = max(0, int(expected_count))
        current_count = text.count("<segment>")

        if current_count > expected_count:
            parts = text.split("<segment>")
            text = "<segment>".join(parts[: expected_count + 1]) + "".join(parts[expected_count + 1 :])
            current_count = expected_count

        if current_count < expected_count:
            missing = expected_count - current_count
            missing_prompts = list(prompts[current_count:expected_count]) if prompts else []
            if len(missing_prompts) < missing:
                filler = missing_prompts[-1] if missing_prompts else "object"
                missing_prompts.extend([filler] * (missing - len(missing_prompts)))
            sentence = self._build_segment_binding_sentence(missing_prompts)
            if sentence:
                if "</think>" in text:
                    text = text.replace("</think>", f" {sentence}\n</think>", 1)
                else:
                    text = f"{text.rstrip()} {sentence}"
            else:
                text = f"{text.rstrip()} {' '.join('<segment>' for _ in range(missing))}"

        return text

    def _normalize_sam3_prompts_per_image(self, sample_prompts, num_images):
        if num_images <= 0:
            return []
        if sample_prompts is None:
            return [None] * num_images
        if num_images == 1:
            return [sample_prompts]

        if isinstance(sample_prompts, (list, tuple)):
            prompt_items = list(sample_prompts)
            if len(prompt_items) == num_images:
                return prompt_items
            return [prompt_items] * num_images
        return [sample_prompts] * num_images

    def _normalize_sam_token_count(self, count):
        count = int(count)
        if self.sam_allow_zero_tokens and count <= 0:
            return 0
        count = max(self.sam_dynamic_min_tokens, count)
        count = min(count, self.sam3_max_masks_per_object)
        return count

    def _estimate_sam_tokens_per_image(self, sample_prompts, num_images):
        default_tokens = [self.sam_dynamic_min_tokens] * max(num_images, 0)
        if num_images <= 0:
            return default_tokens
        if not self.enable_sam_dynamic_tokens:
            return default_tokens

        prompts_per_image = self._normalize_sam3_prompts_per_image(sample_prompts, num_images)
        counts = []
        for image_prompt in prompts_per_image:
            prompt_count = len(self._collect_prompt_texts(image_prompt))
            if prompt_count <= 0:
                counts.append(self.sam_dynamic_min_tokens)
                continue
            est = prompt_count * self.sam3_max_masks_per_object
            counts.append(self._normalize_sam_token_count(est))
        return counts

    def _normalize_exact_sam_counts(self, exact_counts, num_images):
        if num_images <= 0:
            return []
        if exact_counts is None:
            return None
        if isinstance(exact_counts, (int, float)):
            n = self._normalize_sam_token_count(exact_counts)
            return [n] * num_images
        if isinstance(exact_counts, (list, tuple)):
            vals = [int(x) for x in exact_counts if x is not None]
            if len(vals) == 0:
                return None
            vals = [self._normalize_sam_token_count(v) for v in vals]
            if len(vals) >= num_images:
                return vals[:num_images]
            return vals + [vals[-1]] * (num_images - len(vals))
        return None

    def _normalize_exact_sam_sequence(self, exact_sequence):
        if exact_sequence is None:
            return None

        if isinstance(exact_sequence, (int, float)):
            return [self._normalize_sam_token_count(exact_sequence)]

        def _flatten(values):
            flattened = []
            for value in values:
                if value is None:
                    continue
                if isinstance(value, (list, tuple)):
                    flattened.extend(_flatten(value))
                    continue
                try:
                    flattened.append(int(value))
                except (TypeError, ValueError):
                    continue
            return flattened

        if isinstance(exact_sequence, (list, tuple)):
            vals = _flatten(exact_sequence)
            if not vals:
                return None
            return [self._normalize_sam_token_count(v) for v in vals]

        return None

    def _infer_object_count_for_dynamic_sam(
        self,
        exact_tokens_per_seg,
        sam3_segment_prompts,
        assistant_text,
        sam3_text_prompts,
        sam3_exact_tokens_per_image,
        num_image_files,
    ):
        exact_seq = self._normalize_exact_sam_sequence(exact_tokens_per_seg)
        if exact_seq is not None and len(exact_seq) > 0:
            return len(exact_seq)

        if sam3_segment_prompts is not None:
            seg_prompts = self._collect_prompt_texts_keep_order(sam3_segment_prompts)
            if len(seg_prompts) > 0:
                return len(seg_prompts)

        if isinstance(assistant_text, str):
            marker_count = len(SAM_TASK_TOKEN_PATTERN.findall(assistant_text))
            if marker_count > 0:
                return marker_count

        prompt_count = len(self._collect_prompt_texts_keep_order(sam3_text_prompts))
        if prompt_count > 0:
            return prompt_count

        per_image_counts = self._normalize_exact_sam_counts(sam3_exact_tokens_per_image, num_image_files)
        if per_image_counts is not None and len(per_image_counts) > 0:
            return int(sum(per_image_counts))

        return None

    def _resolve_dynamic_sam_counts_for_token_only(
        self,
        sam3_exact_tokens_per_seg,
        sam3_exact_tokens_per_image,
        sam3_text_prompts,
        sam3_segment_prompts,
        assistant_text,
        num_image_files,
    ):
        if self.sam_dynamic_one_token_per_object:
            object_count = self._infer_object_count_for_dynamic_sam(
                exact_tokens_per_seg=sam3_exact_tokens_per_seg,
                sam3_segment_prompts=sam3_segment_prompts,
                assistant_text=assistant_text,
                sam3_text_prompts=sam3_text_prompts,
                sam3_exact_tokens_per_image=sam3_exact_tokens_per_image,
                num_image_files=num_image_files,
            )
            if object_count is None or object_count <= 0:
                object_count = self.sam_dynamic_min_tokens
            return [1] * int(object_count)

        sam_counts = self._normalize_exact_sam_sequence(sam3_exact_tokens_per_seg)
        if sam_counts is None:
            sam_counts = self._normalize_exact_sam_counts(sam3_exact_tokens_per_image, num_image_files)
        if sam_counts is None:
            sam_counts = self._estimate_sam_tokens_per_image(sam3_text_prompts, num_image_files)
        return sam_counts

    def _expand_segment_prompts_by_sam_counts(self, segment_prompts, sam_counts):
        if not self.sam_anchor_unit_span_per_mask:
            return segment_prompts
        if segment_prompts is None:
            return None

        prompts = self._collect_prompt_texts_keep_order(segment_prompts)
        if len(prompts) == 0:
            return []

        if isinstance(sam_counts, (int, float)):
            norm_counts = [int(sam_counts)]
        elif isinstance(sam_counts, (list, tuple)):
            norm_counts = [int(x) for x in sam_counts if x is not None]
        else:
            norm_counts = []

        if len(norm_counts) == 0:
            norm_counts = [1] * len(prompts)

        expanded = []
        for idx, prompt in enumerate(prompts):
            count = int(norm_counts[min(idx, len(norm_counts) - 1)])
            repeat_n = count if count > 0 else 0
            if repeat_n <= 0:
                continue
            expanded.extend([prompt] * int(repeat_n))
        return expanded

    def _filter_zero_count_segment_prompts(self, segment_prompts, sam_counts):
        if segment_prompts is None:
            return None, sam_counts

        prompts = self._collect_prompt_texts_keep_order(segment_prompts)
        if len(prompts) == 0:
            return [], sam_counts

        if isinstance(sam_counts, (int, float)):
            norm_counts = [int(sam_counts)]
        elif isinstance(sam_counts, (list, tuple)):
            norm_counts = [int(x) for x in sam_counts if x is not None]
        else:
            norm_counts = []

        if len(norm_counts) == 0:
            return prompts, sam_counts

        filtered_prompts = []
        filtered_counts = []
        for idx, prompt in enumerate(prompts):
            count = int(norm_counts[min(idx, len(norm_counts) - 1)])
            if count <= 0:
                continue
            filtered_prompts.append(prompt)
            filtered_counts.append(count)

        return filtered_prompts, filtered_counts

    def _expected_sam_anchor_group_count(self, expected_segment_count, sam_counts):
        expected_count = max(0, int(expected_segment_count))
        if not self.sam_anchor_unit_span_per_mask:
            return expected_count

        if sam_counts is None:
            return expected_count

        if isinstance(sam_counts, (int, float)):
            seq = [int(sam_counts)]
        elif isinstance(sam_counts, (list, tuple)):
            seq = [int(x) for x in sam_counts if x is not None]
        else:
            seq = []

        if len(seq) == 0:
            return expected_count

        total = 0
        for count in seq[:expected_count]:
            if count > 0:
                total += int(count)
        if expected_count > len(seq):
            # Pad missing entries conservatively with one anchor span each.
            total += (expected_count - len(seq))
        return max(0, int(total))

    def _expand_expected_sam_group_lengths(self, sam_counts, expected_group_count):
        if sam_counts is None or expected_group_count <= 0:
            return None

        if isinstance(sam_counts, (int, float)):
            seq = [int(sam_counts)]
        elif isinstance(sam_counts, (list, tuple)):
            seq = [int(x) for x in sam_counts if x is not None]
        else:
            seq = []

        if len(seq) == 0:
            return None

        if not self.sam_anchor_unit_span_per_mask:
            lengths = [
                int(seq[min(i, len(seq) - 1)]) * int(self.sam_tokens_per_mask)
                for i in range(int(expected_group_count))
            ]
            return lengths

        lengths = []
        for count in seq:
            if count > 0:
                lengths.extend([self.sam_tokens_per_mask] * int(count))
        if len(lengths) < int(expected_group_count):
            lengths.extend([self.sam_tokens_per_mask] * (int(expected_group_count) - len(lengths)))
        return lengths[: int(expected_group_count)]

    def _count_sam_tokens_in_sam_body(self, body: str) -> int:
        """Classify SAM payload in one SAM span.

        Returns:
            -1: mixed/invalid payload
             0: empty SAM payload (strict zero-token SAM group)
            >0: number of SAM_PAD tokens
        """
        if not isinstance(body, str) or body == "":
            return 0

        residue = body
        sam_pad_count = residue.count(SAM_PAD_TOKEN)
        residue = residue.replace(SAM_PAD_TOKEN, "")
        if residue.strip() != "":
            return -1
        return int(sam_pad_count)

    def _extract_sam_anchor_group_lengths(self, text: str):
        if not isinstance(text, str) or text == "":
            return [], False

        lengths = []
        has_mixed_anchor = False
        for m in SAM_SPAN_PATTERN.finditer(text):
            body = m.group(1)
            sam_count = self._count_sam_tokens_in_sam_body(body)
            if sam_count == -1:
                has_mixed_anchor = True
                continue
            if sam_count > 0:
                lengths.append(int(sam_count))
            elif sam_count == 0 and self.sam_allow_zero_tokens:
                lengths.append(0)
        return lengths, has_mixed_anchor

    def _drop_extra_sam_anchor_groups(self, text: str, keep_groups: int) -> tuple[str, int]:
        """Drop extra SAM spans beyond `keep_groups` in assistant text.

        This keeps group-index alignment between SAM groups and segment prompts.
        """
        if not isinstance(text, str) or text == "":
            return text, 0

        keep_groups = max(0, int(keep_groups))
        out_parts = []
        last = 0
        seen = 0
        removed = 0

        for m in SAM_SPAN_PATTERN.finditer(text):
            s, e = m.span()
            if s < last:  # span already consumed as part of a dropped predecessor's tail
                continue
            body = m.group(1)
            sam_count = self._count_sam_tokens_in_sam_body(body)
            drop_this = False
            is_sam_group = sam_count >= 0 and (sam_count > 0 or self.sam_allow_zero_tokens)
            if is_sam_group:
                if seen >= keep_groups:
                    drop_this = True
                    removed += 1
                else:
                    seen += 1
            out_parts.append(text[last:s])
            if not drop_this:
                out_parts.append(text[s:e])
            elif self.enable_dino_span or self.enable_visual_token_append:
                # A dropped SAM span must take its sidecar with it (VT carriers + the object's
                # dedicated DINO span + its VT carriers), else an orphan DINO span breaks the
                # 1:1 SAM-group <-> DINO-span alignment the branch relies on.
                tail = SAM_SPAN_TAIL_PATTERN.match(text, e)
                if tail is not None:
                    e = tail.end()
            last = e

        out_parts.append(text[last:])
        return "".join(out_parts), int(removed)

    def _run_sam_alignment_checker(
        self,
        sample_index,
        user_text_before,
        user_text_after,
        assistant_text_before,
        assistant_text_after,
        sam_counts,
        sam3_segment_prompts,
        expected_segment_count,
    ):
        if not self.sam_alignment_check:
            return

        errors = []

        if not isinstance(assistant_text_before, str) or assistant_text_before == "":
            errors.append("assistant text is empty before SAM replacement")

        assistant_marker_count = 0
        if isinstance(assistant_text_before, str):
            assistant_marker_count = len(SAM_TASK_TOKEN_PATTERN.findall(assistant_text_before))

        expected_count = assistant_marker_count
        if expected_segment_count is not None:
            expected_count = self._expected_sam_anchor_group_count(expected_segment_count, sam_counts)

        prompt_count = None
        if sam3_segment_prompts is not None:
            prompt_count = len(self._collect_prompt_texts_keep_order(sam3_segment_prompts))
            if prompt_count != expected_count:
                errors.append(
                    f"prompt count ({prompt_count}) != expected segment count ({expected_count})"
                )

        group_lengths, has_mixed_anchor = self._extract_sam_anchor_group_lengths(assistant_text_after)
        if has_mixed_anchor:
            errors.append("found SAM span with invalid non-SAM payload")

        if len(group_lengths) != expected_count:
            errors.append(
                f"SAM anchor group count ({len(group_lengths)}) != expected segment count ({expected_count})"
            )

        if sam_counts is not None and expected_count > 0:
            if len(sam_counts) == 0:
                errors.append("sam_counts is empty while expected segment count > 0")
            else:
                expected_lengths = self._expand_expected_sam_group_lengths(sam_counts, expected_count)
                if len(group_lengths) == expected_count:
                    if expected_lengths is None:
                        errors.append("failed to derive expected SAM group lengths from sam_counts")
                    else:
                        mismatch_idx = [
                            i for i, (a, b) in enumerate(zip(group_lengths, expected_lengths)) if int(a) != int(b)
                        ]
                        if mismatch_idx:
                            errors.append(
                                f"SAM anchor group lengths mismatch at indices {mismatch_idx[:8]} "
                                f"(actual={group_lengths[:8]}, expected={expected_lengths[:8]})"
                            )

        if self.sam_dynamic_one_token_per_object and len(group_lengths) > 0:
            expected_group_len = self.sam_tokens_per_mask if self.sam_anchor_unit_span_per_mask else 1
            non_one = [i for i, n in enumerate(group_lengths) if int(n) != int(expected_group_len)]
            if non_one:
                errors.append(
                    f"one-token-per-object mode violated at indices {non_one[:8]} "
                    f"(expected_group_len={expected_group_len})"
                )

        if isinstance(user_text_after, str):
            user_marker_count = len(SAM_TASK_TOKEN_PATTERN.findall(user_text_after))
            if user_marker_count > 0:
                errors.append(
                    f"user text still contains {user_marker_count} unreplaced SAM task token(s)"
                )

        if not errors:
            return

        message = (
            f"[SAM Alignment Checker] sample={sample_index}: " + "; ".join(errors)
        )
        if self.sam_alignment_check_strict:
            raise ValueError(message)
        print(message)

    def __getitem__(self, i) -> Dict[str, torch.Tensor]:
        
        sources = self.list_data_dict[i]

        legacy_count_fields = [k for k in LEGACY_TOKEN_COUNT_FIELDS if sources.get(k) is not None]
        if legacy_count_fields and self._sam_ignore_legacy_token_counts_warned < self.sam_ignore_legacy_token_counts_warn_limit:
            print(
                "[SAM Dataset] Ignoring legacy token-count field(s): "
                f"sample={i}, fields={legacy_count_fields}. "
                "Use precomputed `sam3_exact_tokens_per_seg` instead."
            )
            self._sam_ignore_legacy_token_counts_warned += 1
        
        num_image_files = 0

        if "image" in sources:
            num_image_files = len(sources["image"])

        elif "video" in sources:
            raise NotImplementedError("Video processing in CoMTDataset is not implemented yet.")


        if 'conversations' in sources:
            new_content = [sources['conversations'][0]['value'], sources['conversations'][1]['value']]
        else:
            new_content = [sources['content'][0]['value'], sources['content'][1]['value']]

        depth_code_ids = sources.get(self.depth_code_field)
        if depth_code_ids is None:
            depth_code_ids = (
                sources.get("depth_code_ids")
                or sources.get("visual_depth_code_ids")
                or sources.get("depth_code_tokens")
            )

        sam_code_ids = sources.get(self.sam_code_field) or sources.get("sam_code_ids")

        tool_usage_label = str(sources.get("tool_usage_label") or "").strip().upper()
        assistant_has_sam_marker = bool(SAM_TASK_TOKEN_PATTERN.findall(new_content[1]))

        sam3_text_prompts = sources.get("sam3_segment_prompts")
        if sam3_text_prompts is None:
            sam3_text_prompts = sources.get("sam3_text_prompts")
        if sam3_text_prompts is None:
            sam3_text_prompts = sources.get("sam3_prompts")
        if sam3_text_prompts is None:
            sam3_text_prompts = sources.get("sam_text_prompts")
        if sam3_text_prompts is None:
            sam3_text_prompts = sources.get("text_prompt")
        sam3_exact_tokens = sources.get("sam3_exact_tokens_per_image")
        if sam3_exact_tokens is None:
            sam3_exact_tokens = sources.get("sam3_exact_tokens")
        if sam3_exact_tokens is None:
            sam3_exact_tokens = sources.get("sam_exact_tokens_per_image")
        sam3_exact_tokens_per_seg = sources.get("sam3_exact_tokens_per_seg")
        if sam3_exact_tokens_per_seg is None:
            sam3_exact_tokens_per_seg = sources.get("sam3_exact_tokens_sequence")
        if sam3_exact_tokens_per_seg is None:
            sam3_exact_tokens_per_seg = sources.get("sam_exact_tokens_per_seg")

        sam3_precomputed_masks_file = (
            sources.get("sam3_precomputed_masks_file")
            or sources.get("sam3_precomputed_masks_path")
            or sources.get("sam3_masks_npz")
        )
        if isinstance(sam3_precomputed_masks_file, str) and sam3_precomputed_masks_file.strip() != "":
            sam3_precomputed_masks_file = sam3_precomputed_masks_file.strip()
            if not os.path.isabs(sam3_precomputed_masks_file):
                sam3_precomputed_masks_file = os.path.abspath(
                    os.path.join(self._dataset_root, sam3_precomputed_masks_file)
                )
        else:
            sam3_precomputed_masks_file = None

        normalized_exact_seq = self._normalize_exact_sam_sequence(sam3_exact_tokens_per_seg)
        has_nonempty_exact_seq = normalized_exact_seq is not None and len(normalized_exact_seq) > 0
        has_nonempty_seg_prompts = len(self._collect_prompt_texts_keep_order(sources.get("sam3_segmentation_prompts"))) > 0

        # v86 <|sam_empty|>: a superclass-absent trace ships its span already rendered
        # (<|sam_start|> + pads + <|sam_empty|>) and has nothing to segment, so it carries no mask
        # file, no exact-token sequence, no prompts and no task marker. Those rows are still labelled
        # SAM, so the strict gate below would reject them. trainer.py closes such a span through
        # `extra_end_ids` and sam_branch.py gives it the `sam_empty_null` target; nothing downstream
        # wants a mask here. The expected-segment fallback returns 0 for them, so the span passes
        # through unrewritten.
        assistant_text_for_sam_empty = new_content[1] if isinstance(new_content[1], str) else ""
        sam_empty_only_row = bool(
            sam3_precomputed_masks_file is None
            and not has_nonempty_exact_seq
            and not has_nonempty_seg_prompts
            and not assistant_has_sam_marker
            and SAM_EMPTY_TOKEN in assistant_text_for_sam_empty
            and SAM_END_TOKEN not in assistant_text_for_sam_empty
        )

        # Mixed CoMT datasets legitimately contain DEPTH/NONE rows without SAM masks.
        # Keep strict precomputed-mask requirements for rows that actually use SAM grounding.
        requires_sam_precomputed_masks = bool(
            self.sam_precomputed_masks_required
            and not sam_empty_only_row
            and (
                tool_usage_label in {"SAM", "BOTH"}
                or assistant_has_sam_marker
                or has_nonempty_exact_seq
                or has_nonempty_seg_prompts
            )
        )

        if requires_sam_precomputed_masks:
            if sam3_precomputed_masks_file is None:
                raise ValueError(
                    f"[SAM Strict] sample={i}: missing `sam3_precomputed_masks_file` while "
                    "`sam_precomputed_masks_required=true`."
                )
            if sam3_exact_tokens_per_seg is None:
                raise ValueError(
                    f"[SAM Strict] sample={i}: missing `sam3_exact_tokens_per_seg` while "
                    "`sam_precomputed_masks_required=true`. Legacy `token_counts` is not used."
                )

        # Normalize image token count before inserting anchor spans.
        if new_content[0].count('<image>') != num_image_files:
            new_content[0] = new_content[0].replace('<image>', '')
            new_content[0] = '<image>' * num_image_files + new_content[0]

        # if new_content[0].count('<image>') != num_image_files:
        #     new_content[0] = new_content[0].replace('<image>', '') # removed all
        #     new_content[0] = '<image>' * num_image_files + new_content[0] # add correct number at the beginning

        sam3_segment_prompts = None
        expected_segment_count = self._infer_expected_segment_marker_count(sam3_exact_tokens_per_seg)
        if expected_segment_count is None:
            expected_segment_count = self._infer_expected_segment_count_fallback(
                sources=sources,
                sam3_text_prompts=sam3_text_prompts,
                sam3_exact_tokens_per_image=sam3_exact_tokens,
                assistant_text=new_content[1],
                num_image_files=num_image_files,
            )
        expected_segment_count = max(0, int(expected_segment_count))
        if expected_segment_count > 0:
            segment_prompts = self._resolve_segment_prompts(sources, sam3_text_prompts, expected_segment_count)
            filtered_counts = normalized_exact_seq
            if filtered_counts is not None:
                segment_prompts, filtered_counts = self._filter_zero_count_segment_prompts(
                    segment_prompts, filtered_counts
                )
                expected_segment_count = len(self._collect_prompt_texts_keep_order(segment_prompts))
                sam3_exact_tokens_per_seg = [1] * expected_segment_count
            else:
                pass

            sam3_segment_prompts = segment_prompts
            if expected_segment_count > 0:
                new_content[1] = self._enforce_reasoning_segment_tokens(
                    new_content[1], expected_segment_count, segment_prompts
                )
            else:
                new_content[1] = self._enforce_reasoning_segment_tokens(new_content[1], 0, [])

            if requires_sam_precomputed_masks:
                resolved_prompt_count = len(self._collect_prompt_texts_keep_order(segment_prompts))
                marker_count = len(SAM_TASK_TOKEN_PATTERN.findall(new_content[1])) if isinstance(new_content[1], str) else 0
                if marker_count != resolved_prompt_count:
                    raise ValueError(
                        f"[SAM Strict] sample={i}: marker/prompt mismatch after normalization "
                        f"(markers={marker_count}, prompts={resolved_prompt_count})."
                    )
        sam3_segment_prompts_for_training = sam3_segment_prompts

        if self.enable_sam_dynamic_tokens and SAM_PAD_TOKEN in self.anchor_tokens:
            sam_counts = self._resolve_dynamic_sam_counts_for_token_only(
                sam3_exact_tokens_per_seg=sam3_exact_tokens_per_seg,
                sam3_exact_tokens_per_image=sam3_exact_tokens,
                sam3_text_prompts=sam3_text_prompts,
                sam3_segment_prompts=sam3_segment_prompts,
                assistant_text=new_content[1],
                num_image_files=num_image_files,
            )
            sam3_segment_prompts_for_training = sam3_segment_prompts
            min_sam_tokens_for_replace = 0 if self.sam_allow_zero_tokens else self.sam_dynamic_min_tokens
            user_text_before_replace = new_content[0]
            assistant_text_before_replace = new_content[1]
            new_content[0] = replace_task_tokens_with_dynamic_anchor_spans(
                new_content[0],
                sam_counts,
                min_sam_tokens=min_sam_tokens_for_replace,
                allow_zero_tokens=self.sam_allow_zero_tokens,
                sam_anchor_unit_span_per_mask=self.sam_anchor_unit_span_per_mask,
                sam_tokens_per_mask=self.sam_tokens_per_mask,
                append_visual_tokens=self.enable_visual_token_append,
                append_dino_span=self.enable_dino_span,
                dino_tokens_per_mask=self.dino_tokens_per_mask,
            )
            new_content[1] = replace_task_tokens_with_dynamic_anchor_spans(
                new_content[1],
                sam_counts,
                min_sam_tokens=min_sam_tokens_for_replace,
                allow_zero_tokens=self.sam_allow_zero_tokens,
                sam_anchor_unit_span_per_mask=self.sam_anchor_unit_span_per_mask,
                sam_tokens_per_mask=self.sam_tokens_per_mask,
                append_visual_tokens=self.enable_visual_token_append,
                append_dino_span=self.enable_dino_span,
                dino_tokens_per_mask=self.dino_tokens_per_mask,
            )
            if self.sam_drop_extra_anchor_groups:
                keep_groups = self._expected_sam_anchor_group_count(expected_segment_count, sam_counts)
                if sam3_segment_prompts_for_training is not None:
                    keep_groups = len(self._collect_prompt_texts_keep_order(sam3_segment_prompts_for_training))
                sanitized_text, removed_groups = self._drop_extra_sam_anchor_groups(
                    new_content[1], keep_groups
                )
                if removed_groups > 0:
                    if self._sam_drop_extra_anchor_groups_warned < self.sam_drop_extra_anchor_groups_warn_limit:
                        print(
                            "[SAM Dataset Sanitize] "
                            f"sample={i}: dropped {removed_groups} extra SAM anchor group(s) "
                            f"(keep_groups={keep_groups}). This is unexpected and usually indicates "
                            "dataset/token alignment mismatch."
                        )
                    self._sam_drop_extra_anchor_groups_warned += 1
                new_content[1] = sanitized_text
            self._run_sam_alignment_checker(
                sample_index=i,
                user_text_before=user_text_before_replace,
                user_text_after=new_content[0],
                assistant_text_before=assistant_text_before_replace,
                assistant_text_after=new_content[1],
                sam_counts=sam_counts,
                sam3_segment_prompts=sam3_segment_prompts_for_training,
                expected_segment_count=expected_segment_count,
            )
            sam_counts_for_training = sam_counts
        else:
            new_content[0] = replace_task_tokens_with_anchor_spans(
                new_content[0], sam_tokens_per_mask=self.sam_tokens_per_mask
            )
            new_content[1] = replace_task_tokens_with_anchor_spans(
                new_content[1], sam_tokens_per_mask=self.sam_tokens_per_mask
            )
            sam_counts_for_training = None

        if self.enable_visual_code_prediction:
            new_content[1] = replace_depth_anchor_spans_with_code_spans(
                new_content[1],
                depth_code_ids,
                codebook_size=self.visual_codebook_size,
                code_token_prefix=self.visual_code_token_prefix,
                tokens_per_group=self.depth_code_tokens_per_group,
                keep_anchor_pad=self.visual_code_keep_anchor_pad,
            )

        if self.enable_sam_code_prediction:
            new_content[1] = replace_sam_anchor_spans_with_code_spans(
                new_content[1],
                sam_code_ids,
                codebook_size=self.sam_codebook_size,
                code_token_prefix=self.sam_code_token_prefix,
                tokens_per_group=self.sam_code_tokens_per_group,
            )
            
        if new_content[0].count('<image>') != num_image_files:
            new_content[0] = new_content[0].replace('<image>', '') # removed all
            new_content[0] = '<image>' * num_image_files + new_content[0] # add correct number at the beginning

        # v49 pointer supervision: 1-based final-tag index per <point> occurrence (text order)
        # -> 0-based SAM-span ordinal, matching extract_sam_token_groups span order.
        pointer_targets = sources.get('v49_pointer_tag_idx')
        if isinstance(pointer_targets, list) and pointer_targets:
            pointer_targets = [int(t) - 1 for t in pointer_targets if int(t) >= 1]
        else:
            pointer_targets = None

        data_dict = {
            '_prompt': [{'content': new_content[0], 'role': 'user'}],
            '_response': [{'content': new_content[1], 'role': 'assistant'}],
            '_system': "",
            '_tools': '',
            '_images': sources.get('image', []),
            '_videos': None,
            '_audios': None,
            '_sam3_text_prompts': sam3_segment_prompts,
            '_sam3_segment_prompts': sam3_segment_prompts_for_training,
            '_sam3_precomputed_masks_file': sam3_precomputed_masks_file,
            '_pointer_targets': pointer_targets,
        }
        return data_dict
