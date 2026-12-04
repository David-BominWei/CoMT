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

import os
from collections.abc import Callable
from contextlib import nullcontext

import numpy as np
import torch
import torch.nn.functional as F

# Dynamic-resolution: the SAM3 teacher encodes images at this square resolution (px). Set ONCE per
# process via set_sam_image_resolution() at backbone construction (constant thereafter -> DDP-safe).
# Higher res => finer SAM features => predicted masks carry real high-res detail. Default 256 (legacy).
_SAM_IMAGE_RESOLUTION = 256


def set_sam_image_resolution(resolution: int) -> None:
    global _SAM_IMAGE_RESOLUTION
    _SAM_IMAGE_RESOLUTION = int(resolution)

try:
    from sam3.model_builder import build_sam3_image_model
    from sam3.model.sam3_image_processor import Sam3Processor
    from sam3.model.geometry_encoders import Prompt as Sam3Prompt
    _SAM3_IMPORT_ERROR = None
except Exception as sam3_import_error:
    build_sam3_image_model = None
    Sam3Processor = None
    Sam3Prompt = None
    _SAM3_IMPORT_ERROR = sam3_import_error

try:
    from depth_anything_v2.dpt import DepthAnythingV2
    _DEPTH_IMPORT_ERROR = None
except Exception as depth_import_error:
    DepthAnythingV2 = None
    _DEPTH_IMPORT_ERROR = depth_import_error


DEFAULT_SAM3_MAX_MASKS_PER_OBJECT = 8
DEBUG_SAM3_QUERY_IOU = True
DEBUG_SAM3_QUERY_IOU_TOPK = 10
DEBUG_SAM3_QUERY_IOU_THRESHOLD = 0.5


def normalize_anchor_model_ids(anchor_model_id) -> list[str]:
    if anchor_model_id is None:
        return []
    if isinstance(anchor_model_id, str):
        return [item.strip().lower() for item in anchor_model_id.split(",") if item.strip()]
    return [str(item).strip().lower() for item in anchor_model_id if str(item).strip()]


def build_sam3_geometric_prompt(
    *,
    num_prompts: int,
    device: torch.device,
    point_coords: torch.Tensor | None = None,
    point_valid_mask: torch.Tensor | None = None,
):
    if Sam3Prompt is None:
        raise RuntimeError("SAM3 Prompt class is unavailable.")

    empty_boxes = torch.zeros((0, num_prompts, 4), device=device, dtype=torch.float32)
    empty_box_mask = torch.zeros((num_prompts, 0), device=device, dtype=torch.bool)
    if point_coords is None or point_coords.numel() == 0:
        return Sam3Prompt(
            box_embeddings=empty_boxes,
            box_mask=empty_box_mask,
        )

    if point_coords.dim() == 2:
        point_coords = point_coords.unsqueeze(0)
    point_coords = point_coords.to(device=device, dtype=torch.float32)
    num_points = int(point_coords.size(0))
    if point_valid_mask is None:
        point_mask = torch.zeros((num_prompts, num_points), device=device, dtype=torch.bool)
    else:
        point_valid_mask = point_valid_mask.to(device=device, dtype=torch.bool).view(num_prompts, 1)
        point_mask = (~point_valid_mask).expand(-1, num_points).contiguous()
    point_labels = torch.ones((num_points, num_prompts), device=device, dtype=torch.long)
    return Sam3Prompt(
        box_embeddings=empty_boxes,
        box_mask=empty_box_mask,
        point_embeddings=point_coords,
        point_mask=point_mask,
        point_labels=point_labels,
    )


def _build_sam3_query_iou_debug(
    pred_masks: torch.Tensor,
    score: torch.Tensor,
    *,
    topk: int = DEBUG_SAM3_QUERY_IOU_TOPK,
    threshold: float = DEBUG_SAM3_QUERY_IOU_THRESHOLD,
) -> list[dict[str, torch.Tensor]] | None:
    if pred_masks.dim() != 4 or score.dim() != 2:
        return None

    topk = max(1, min(int(topk), int(pred_masks.size(1))))
    debug_rows: list[dict[str, torch.Tensor]] = []
    for prompt_idx in range(int(pred_masks.size(0))):
        topk_vals, topk_idx = score[prompt_idx].topk(topk)
        topk_masks = pred_masks[prompt_idx, topk_idx].float().sigmoid() > float(threshold)
        topk_masks = topk_masks.flatten(1)
        inter = (topk_masks[:, None] & topk_masks[None, :]).sum(-1).float()
        union = (topk_masks[:, None] | topk_masks[None, :]).sum(-1).float().clamp_min(1.0)
        iou = inter / union
        debug_rows.append(
            {
                "prompt_idx": torch.tensor(prompt_idx),
                "indices": topk_idx.detach().cpu(),
                "values": topk_vals.detach().cpu(),
                "iou": iou.detach().cpu(),
            }
        )
    return debug_rows


class AnchorBackbones:
    def __init__(
        self,
        *,
        device: str | torch.device = "cpu",
        sam3=None,
        sam3_processor=None,
        depth_model=None,
        depth_layer_idx: list[int] | None = None,
        sam3_prompt_mask_dedup_iou: float = 0.95,
        depth_teacher_feature_fn: Callable | None = None,
        sam3_teacher_bf16: bool = False,
    ) -> None:
        self.device = torch.device(device)
        self.sam3 = sam3
        self.sam3_processor = sam3_processor
        self.depth_model = depth_model
        self.depth_layer_idx = list(depth_layer_idx) if depth_layer_idx is not None else None
        self.sam3_prompt_mask_dedup_iou = float(sam3_prompt_mask_dedup_iou)
        self.depth_teacher_feature_fn = depth_teacher_feature_fn
        self.sam3_teacher_bf16 = bool(sam3_teacher_bf16)

    def _sam3_compute_dtype(self) -> torch.dtype:
        return torch.bfloat16 if self.sam3_teacher_bf16 else torch.float32

    def _cast_floating_tree(self, value):
        target_dtype = self._sam3_compute_dtype()

        if torch.is_tensor(value):
            if value.is_floating_point():
                return value.to(device=self.device, dtype=target_dtype)
            return value.to(device=self.device)
        if isinstance(value, dict):
            return {key: self._cast_floating_tree(item) for key, item in value.items()}
        if isinstance(value, list):
            return [self._cast_floating_tree(item) for item in value]
        if isinstance(value, tuple):
            return tuple(self._cast_floating_tree(item) for item in value)
        if hasattr(value, "__dict__") and value.__class__.__module__.startswith("sam3."):
            for key, item in vars(value).items():
                setattr(value, key, self._cast_floating_tree(item))
            return value
        return value

    def _sam3_autocast_context(self):
        enabled = self.sam3_teacher_bf16 and self.device.type in {"cuda", "cpu"}
        if enabled and self.device.type == "cuda" and not torch.cuda.is_bf16_supported():
            raise ValueError("`sam3_teacher_bf16=true` requires CUDA bf16 support on the current device.")
        if enabled:
            return torch.autocast(device_type=self.device.type, dtype=torch.bfloat16)
        return nullcontext()

    def set_device(self, device: str | torch.device) -> None:
        self.device = torch.device(device)
        if self.sam3 is not None:
            self.sam3.to(device=self.device, dtype=self._sam3_compute_dtype())
        if self.sam3_processor is not None:
            self.sam3_processor.device = self.device
        if self.depth_model is not None:
            # Keep the frozen depth teacher in fp32. It is only used for target
            # feature extraction, and mixed precision here has been unstable.
            self.depth_model.to(device=self.device, dtype=torch.float32)

    @torch.no_grad()
    def get_sam3_image_state(self, image):
        if self.sam3_processor is None:
            raise RuntimeError("SAM3 processor is unavailable.")
        image_resized = image.convert("RGB").resize((_SAM_IMAGE_RESOLUTION, _SAM_IMAGE_RESOLUTION))
        with self._sam3_autocast_context():
            state = self.sam3_processor.set_image(image_resized)
        state = self._cast_floating_tree(state)
        return {
            "image": image_resized,
            "state": state,
        }

    def _build_sam3_find_input(
        self,
        *,
        num_prompts: int,
        device: torch.device,
    ):
        if self.sam3_processor is None:
            raise RuntimeError("SAM3 processor is unavailable.")
        find_stage_cls = type(self.sam3_processor.find_stage)
        return find_stage_cls(
            img_ids=torch.zeros(num_prompts, dtype=torch.long, device=device),
            # `_encode_prompt()` still indexes `language_features` before checking
            # `encode_text=False`, so keep a single dummy text id alive here.
            text_ids=torch.zeros(num_prompts, dtype=torch.long, device=device),
            input_boxes=None,
            input_boxes_mask=None,
            input_boxes_label=None,
            input_points=None,
            input_points_mask=None,
        )

    def _forward_sam3_with_visual_prompts(
        self,
        *,
        backbone_out: dict,
        find_input,
        geometric_prompt,
        visual_prompt_embeddings: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        if visual_prompt_embeddings.dim() != 3:
            raise ValueError(
                "SAM3 visual prompt embeddings must have shape [T, P, C], got "
                f"{tuple(visual_prompt_embeddings.shape)}."
            )

        num_prompts = int(visual_prompt_embeddings.size(1))
        seq_len = int(visual_prompt_embeddings.size(0))
        prompt_width = int(visual_prompt_embeddings.size(-1))
        device = visual_prompt_embeddings.device

        backbone_out = self._cast_floating_tree(dict(backbone_out))
        dummy_language_features = visual_prompt_embeddings.new_zeros((1, 1, prompt_width))
        dummy_language_mask = torch.zeros((1, 1), dtype=torch.bool, device=device)
        visual_prompt_mask = torch.zeros((num_prompts, seq_len), dtype=torch.bool, device=device)
        geometric_prompt = self._cast_floating_tree(geometric_prompt)

        backbone_out["language_features"] = dummy_language_features
        backbone_out["language_mask"] = dummy_language_mask
        backbone_out["language_embeds"] = dummy_language_features

        prompt, prompt_mask, backbone_out = self.sam3._encode_prompt(
            backbone_out=backbone_out,
            find_input=find_input,
            geometric_prompt=geometric_prompt,
            visual_prompt_embed=visual_prompt_embeddings,
            visual_prompt_mask=visual_prompt_mask,
            encode_text=False,
        )
        backbone_out, encoder_out, _ = self.sam3._run_encoder(
            backbone_out=backbone_out,
            find_input=find_input,
            prompt=prompt,
            prompt_mask=prompt_mask,
        )
        backbone_out = self._cast_floating_tree(backbone_out)
        encoder_out = self._cast_floating_tree(encoder_out)
        prompt = self._cast_floating_tree(prompt)
        out = {
            "encoder_hidden_states": encoder_out["encoder_hidden_states"],
            "prev_encoder_out": {
                "encoder_out": encoder_out,
                "backbone_out": backbone_out,
            },
        }
        out, hs = self.sam3._run_decoder(
            memory=out["encoder_hidden_states"],
            pos_embed=encoder_out["pos_embed"],
            src_mask=encoder_out["padding_mask"],
            out=out,
            prompt=prompt,
            prompt_mask=prompt_mask,
            encoder_out=encoder_out,
        )
        self.sam3._run_segmentation_heads(
            out=out,
            backbone_out=backbone_out,
            img_ids=find_input.img_ids,
            vis_feat_sizes=encoder_out["vis_feat_sizes"],
            encoder_hidden_states=out["encoder_hidden_states"],
            prompt=prompt,
            prompt_mask=prompt_mask,
            hs=hs,
        )
        return out

    def decode_sam3_with_visual_prompt_embeddings(
        self,
        sam3_image_state,
        visual_prompt_embeddings: torch.Tensor,
        *,
        point_coords: torch.Tensor | None = None,
        point_valid_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if sam3_image_state is None:
            return visual_prompt_embeddings.new_zeros((0, 256, 256), dtype=torch.float32)
        if self.sam3 is None or self.sam3_processor is None:
            raise RuntimeError("SAM3 decode requested but SAM3 is unavailable.")

        image = sam3_image_state["image"]
        state = sam3_image_state["state"]
        original_h, original_w = image.size[1], image.size[0]

        visual_prompt_embeddings = visual_prompt_embeddings.to(dtype=self._sam3_compute_dtype())
        if visual_prompt_embeddings.dim() == 1:
            visual_prompt_embeddings = visual_prompt_embeddings.view(1, 1, -1)
        elif visual_prompt_embeddings.dim() == 2:
            visual_prompt_embeddings = visual_prompt_embeddings.unsqueeze(0)
        if visual_prompt_embeddings.numel() == 0:
            return visual_prompt_embeddings.new_zeros((0, original_h, original_w), dtype=torch.float32)

        visual_prompt_embeddings = visual_prompt_embeddings.to(device=self.device)
        # Keep the raw projected prompt magnitudes for now. The old fake-text path
        # already showed collapse without normalization, and we want the new direct
        # visual-prompt path to be easy to reason about during bring-up.
        num_prompts = int(visual_prompt_embeddings.size(1))

        find_input = self._build_sam3_find_input(
            num_prompts=num_prompts,
            device=visual_prompt_embeddings.device,
        )
        geometric_prompt = build_sam3_geometric_prompt(
            num_prompts=num_prompts,
            device=visual_prompt_embeddings.device,
            point_coords=point_coords,
            point_valid_mask=point_valid_mask,
        )
        with self._sam3_autocast_context():
            out = self._forward_sam3_with_visual_prompts(
                backbone_out=state["backbone_out"],
                find_input=find_input,
                geometric_prompt=geometric_prompt,
                visual_prompt_embeddings=visual_prompt_embeddings,
            )
        pred_masks = out.get("pred_masks", None)
        if pred_masks is None or pred_masks.numel() == 0:
            return visual_prompt_embeddings.new_zeros((0, original_h, original_w), dtype=torch.float32)

        pred_masks = pred_masks.float()
        debug_query_cluster = None
        if pred_masks.dim() == 4:
            pred_logits = out.get("pred_logits", None)
            if pred_logits is not None and pred_logits.numel() > 0:
                score = pred_logits.float().sigmoid().squeeze(-1)
                presence_logit = out.get("presence_logit_dec", None)
                if presence_logit is not None and presence_logit.numel() > 0:
                    score = score * presence_logit.float().sigmoid()
            else:
                score = pred_masks.flatten(2).mean(-1)
            # DEBUG HELPER:
            # Inspect `debug_query_cluster[0]["indices"]`, `["values"]`, and `["iou"]`
            # in the breakpoint below. Set `DEBUG_SAM3_QUERY_IOU = False` when done.
            if DEBUG_SAM3_QUERY_IOU:
                debug_query_cluster = _build_sam3_query_iou_debug(
                    pred_masks,
                    score,
                    topk=DEBUG_SAM3_QUERY_IOU_TOPK,
                    threshold=DEBUG_SAM3_QUERY_IOU_THRESHOLD,
                )

            best_idx = torch.argmax(score, dim=1)
            batch_idx = torch.arange(pred_masks.size(0), device=pred_masks.device)
            pred_masks = pred_masks[batch_idx, best_idx]
        elif pred_masks.dim() == 2:
            pred_masks = pred_masks.unsqueeze(0)
        elif pred_masks.dim() != 3:
            return visual_prompt_embeddings.new_zeros((0, original_h, original_w), dtype=torch.float32)

        if pred_masks.shape[-2:] != (original_h, original_w):
            pred_masks = F.interpolate(
                pred_masks.unsqueeze(1),
                size=(original_h, original_w),
                mode="bilinear",
                align_corners=False,
            ).squeeze(1)

        # DEBUG BREAKPOINT:
        # Inspect raw SAM3 `out`, `score`, `best_idx`, and selected `pred_masks`
        # before returning from decode. For top-k query overlap, inspect
        # `debug_query_cluster`.
        # import ipdb; ipdb.set_trace()  # --- IGNORE ---
        return pred_masks

    def decode_sam3_with_token_embeddings(
        self,
        sam3_image_state,
        token_embeddings: torch.Tensor,
        *,
        point_coords: torch.Tensor | None = None,
        point_valid_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        # Backward-compatible alias kept during the refactor. The implementation
        # now decodes via SAM3 visual prompt embeddings instead of fake text
        # language features.
        return self.decode_sam3_with_visual_prompt_embeddings(
            sam3_image_state,
            token_embeddings,
            point_coords=point_coords,
            point_valid_mask=point_valid_mask,
        )

    @torch.no_grad()
    def get_sam_gt_masks_from_text_prompt(self, image, text_prompt) -> torch.Tensor:
        prompt_texts = self._collect_prompt_texts(text_prompt)
        empty_masks = self._empty_sam_masks()
        if len(prompt_texts) == 0:
            return empty_masks
        if self.sam3_processor is None:
            raise RuntimeError("SAM3 processor is unavailable.")

        image_resized = image.convert("RGB").resize((_SAM_IMAGE_RESOLUTION, _SAM_IMAGE_RESOLUTION))
        state = self.sam3_processor.set_image(image_resized)
        prompt_masks = []
        for prompt_text in prompt_texts:
            output = self.sam3_processor.set_text_prompt(state=state, prompt=prompt_text)
            decoded_masks = self._select_sam3_prompt_masks(
                masks=output.get("masks"),
                scores=output.get("scores"),
                max_masks_per_prompt=self._get_sam3_prompt_mask_cap(),
            )
            if decoded_masks is None:
                continue
            if decoded_masks.dim() == 2:
                prompt_masks.append(decoded_masks)
            else:
                prompt_masks.extend(decoded_masks.unbind(0))

        if len(prompt_masks) == 0:
            return empty_masks

        prompt_masks = torch.stack(prompt_masks, dim=0)
        prompt_masks = self._dedupe_prompt_masks_no_cap(prompt_masks)
        if prompt_masks is None:
            return empty_masks
        return prompt_masks

    @torch.no_grad()
    def get_depth_teacher_feature(self, image) -> torch.Tensor:
        if self.depth_teacher_feature_fn is not None:
            return self.depth_teacher_feature_fn(image)
        if self.depth_model is None:
            raise RuntimeError("Depth teacher requested but depth model is unavailable.")

        raw_img = image.convert("RGB").resize((256, 256))
        raw_img = np.array(raw_img)
        img, _ = self.depth_model.image2tensor(raw_img)
        img = img.to(device=self.device, dtype=torch.float32).contiguous()

        layer_idx = self.depth_layer_idx
        if layer_idx is None:
            encoder = getattr(self.depth_model, "encoder", None)
            index_map = getattr(self.depth_model, "intermediate_layer_idx", {})
            layer_idx = list(index_map.get(encoder, []))
        if not layer_idx:
            raise RuntimeError("Depth teacher layer indices are unavailable.")

        autocast_kwargs = {"device_type": self.device.type, "enabled": False}
        with torch.autocast(**autocast_kwargs):
            features = self.depth_model.pretrained.get_intermediate_layers(
                img,
                layer_idx,
                return_class_token=True,
            )
        last_feature = features[-1]
        if isinstance(last_feature, tuple) and len(last_feature) == 2:
            patch_tokens, cls_token = last_feature
        else:
            patch_tokens, cls_token = last_feature, None

        if cls_token is not None:
            if cls_token.dim() == 3 and cls_token.size(1) == 1:
                cls_token = cls_token[:, 0]
            return cls_token.squeeze(0).float()

        return patch_tokens.mean(dim=1).squeeze(0).float()

    def _empty_sam_masks(self) -> torch.Tensor:
        return torch.empty((0, 256, 256), dtype=torch.float32, device=self.device)

    def _flatten_prompt_text(self, prompt) -> str | None:
        if prompt is None:
            return None
        if isinstance(prompt, str):
            prompt = prompt.strip()
            return prompt if prompt else None
        prompt = str(prompt).strip()
        return prompt if prompt else None

    def _collect_prompt_texts(self, prompt) -> list[str]:
        if prompt is None:
            return []
        if isinstance(prompt, (list, tuple)):
            texts = []
            for item in prompt:
                texts.extend(self._collect_prompt_texts(item))
            uniq = []
            seen = set()
            for text in texts:
                key = text.lower()
                if key in seen:
                    continue
                seen.add(key)
                uniq.append(text)
            return uniq
        text = self._flatten_prompt_text(prompt)
        return [text] if text else []

    def _compute_binary_iou_2d(self, mask_a: torch.Tensor, mask_b: torch.Tensor) -> torch.Tensor:
        mask_a = mask_a > 0.5
        mask_b = mask_b > 0.5
        inter = (mask_a & mask_b).sum().float()
        union = (mask_a | mask_b).sum().float().clamp_min(1.0)
        return inter / union

    def _compute_mask_bbox_center_2d(self, mask: torch.Tensor) -> tuple[float, float, float, float]:
        mask_bin = mask > 0.5
        ys, xs = torch.nonzero(mask_bin, as_tuple=True)
        if xs.numel() == 0:
            return float("inf"), float("inf"), float("inf"), float("inf")

        x_min = float(xs.min().item())
        x_max = float(xs.max().item())
        y_min = float(ys.min().item())
        y_max = float(ys.max().item())
        center_x = 0.5 * (x_min + x_max)
        center_y = 0.5 * (y_min + y_max)
        return center_x, center_y, x_min, y_min

    def sort_masks_left_to_right(self, masks, return_order: bool = False):
        if masks is None:
            return (None, None) if return_order else None
        if masks.dim() == 2:
            masks = masks.unsqueeze(0)
        if masks.dim() != 3 or masks.size(0) <= 1:
            if return_order:
                order = None
                if masks is not None and masks.dim() == 3 and masks.size(0) == 1:
                    order = torch.zeros((1,), dtype=torch.long, device=masks.device)
                return masks, order
            return masks

        keyed_indices = []
        for idx in range(int(masks.size(0))):
            center_x, center_y, x_min, y_min = self._compute_mask_bbox_center_2d(masks[idx])
            keyed_indices.append((center_x, center_y, x_min, y_min, idx))
        keyed_indices.sort(key=lambda item: (item[0], item[1], item[2], item[3], item[4]))

        order = torch.tensor([item[4] for item in keyed_indices], dtype=torch.long, device=masks.device)
        sorted_masks = masks.index_select(0, order)
        if return_order:
            return sorted_masks, order
        return sorted_masks

    def _get_sam3_prompt_mask_cap(self) -> int:
        return DEFAULT_SAM3_MAX_MASKS_PER_OBJECT

    def _select_sam3_prompt_masks(
        self,
        masks,
        scores=None,
        max_masks_per_prompt: int | None = None,
    ) -> torch.Tensor | None:
        if max_masks_per_prompt is None:
            max_masks_per_prompt = self._get_sam3_prompt_mask_cap()
        max_masks_per_prompt = max(1, int(max_masks_per_prompt))

        if masks is None:
            return None
        if not torch.is_tensor(masks):
            masks = torch.as_tensor(masks)
        masks = masks.to(self.device)

        if masks.dim() == 4 and masks.size(1) == 1:
            masks = masks[:, 0]
        elif masks.dim() == 4 and masks.size(0) == 1:
            masks = masks[0]
        elif masks.dim() == 2:
            masks = masks.unsqueeze(0)
        if masks.dim() != 3 or masks.size(0) == 0:
            return None

        if scores is not None:
            if not torch.is_tensor(scores):
                scores = torch.as_tensor(scores)
            scores = scores.to(masks.device).float().flatten()
            if scores.numel() == masks.size(0):
                sorted_indices = torch.argsort(scores, descending=True)
            else:
                sorted_indices = torch.arange(masks.size(0), device=masks.device)
        else:
            sorted_indices = torch.arange(masks.size(0), device=masks.device)

        selected_masks = []
        for idx in sorted_indices.tolist():
            mask_bin = (masks[idx] > 0.5).float()
            if float(mask_bin.sum().item()) <= 0:
                continue

            is_duplicate = False
            for existing_mask in selected_masks:
                iou = self._compute_binary_iou_2d(mask_bin, existing_mask)
                if float(iou.item()) >= self.sam3_prompt_mask_dedup_iou:
                    is_duplicate = True
                    break
            if is_duplicate:
                continue

            selected_masks.append(mask_bin)
            if len(selected_masks) >= max_masks_per_prompt:
                break

        if len(selected_masks) == 0:
            return None
        selected = torch.stack(selected_masks, dim=0)
        return self.sort_masks_left_to_right(selected)

    def _dedupe_prompt_masks_no_cap(self, prompt_masks: torch.Tensor | None) -> torch.Tensor | None:
        if prompt_masks is None:
            return None
        if prompt_masks.dim() == 2:
            prompt_masks = prompt_masks.unsqueeze(0)
        if prompt_masks.numel() == 0:
            return prompt_masks[:0]
        return self._select_sam3_prompt_masks(
            masks=prompt_masks,
            scores=None,
            max_masks_per_prompt=None,
        )

def load_anchor_backbones(
    anchor_model_id,
    *,
    device: str | torch.device = "cpu",
    sam3_teacher_bf16: bool = False,
) -> AnchorBackbones:
    anchor_model_ids = set(normalize_anchor_model_ids(anchor_model_id))
    unsupported_anchor_ids = anchor_model_ids.difference({"sam3", "depth"})
    if unsupported_anchor_ids:
        unsupported_list = ", ".join(sorted(unsupported_anchor_ids))
        raise ValueError(
            f"Unsupported anchor_model_id entries: {unsupported_list}. Only `sam3` and `depth` are supported."
        )

    init_kwargs = {
        "device": device,
        "sam3_teacher_bf16": bool(sam3_teacher_bf16),
    }

    if "sam3" in anchor_model_ids:
        if build_sam3_image_model is None or Sam3Processor is None:
            raise ImportError(
                "`anchor_model_id` includes `sam3`, but SAM3 is not installed. "
                "Please install facebookresearch/sam3 first."
            ) from _SAM3_IMPORT_ERROR

        sam3_checkpoint = os.environ.get("SAM3_CHECKPOINT_PATH", "").strip() or None
        sam3_load_from_hf = sam3_checkpoint is None
        sam3 = build_sam3_image_model(
            checkpoint_path=sam3_checkpoint,
            load_from_HF=sam3_load_from_hf,
            device="cpu",
            eval_mode=True,
            enable_segmentation=True,
            enable_inst_interactivity=False,
        )
        for parameter in sam3.parameters():
            parameter.requires_grad = False
        sam3 = sam3.eval()
        init_kwargs["sam3"] = sam3
        init_kwargs["sam3_processor"] = Sam3Processor(sam3, device="cpu")

    if "depth" in anchor_model_ids:
        if DepthAnythingV2 is None:
            raise ImportError("DepthAnythingV2 is unavailable.") from _DEPTH_IMPORT_ERROR

        depth_model_config = {"encoder": "vitl", "features": 256, "out_channels": [256, 512, 1024, 1024]}
        depth_checkpoint = os.path.join(os.environ.get("COMT_TEACHERS_DIR", ""), "Depth-Anything-V2-Large", "depth_anything_v2_vitl.pth")  # same weights as src/experts/depth_anything_v2
        depth_model = DepthAnythingV2(**depth_model_config)
        depth_model.load_state_dict(torch.load(depth_checkpoint, map_location="cpu"))
        for parameter in depth_model.parameters():
            parameter.requires_grad = False
        init_kwargs["depth_model"] = depth_model.eval()
        init_kwargs["depth_layer_idx"] = [4, 11, 17, 23]

    backbones = AnchorBackbones(**init_kwargs)
    backbones.set_device(device)
    return backbones


__all__ = ["AnchorBackbones", "build_sam3_geometric_prompt", "load_anchor_backbones", "normalize_anchor_model_ids"]
