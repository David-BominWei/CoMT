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

from collections.abc import Sequence

import torch
import torch.nn.functional as F


def dice_loss(
    inputs: torch.Tensor,
    targets: torch.Tensor,
    num_masks: float,
    scale: float = 1000.0,
    eps: float = 1e-6,
) -> torch.Tensor:
    inputs = inputs.sigmoid()
    inputs = inputs.flatten(1, 2)
    targets = targets.flatten(1, 2)
    numerator = 2 * (inputs / scale * targets).sum(-1)
    denominator = (inputs / scale).sum(-1) + (targets / scale).sum(-1)
    loss = 1 - (numerator + eps) / (denominator + eps)
    return loss.sum() / (num_masks + 1e-8)


def sigmoid_ce_loss(
    inputs: torch.Tensor,
    targets: torch.Tensor,
    num_masks: float,
) -> torch.Tensor:
    loss = F.binary_cross_entropy_with_logits(inputs, targets, reduction="none")
    return loss.flatten(1, 2).mean(1).sum() / (num_masks + 1e-8)


def _normalize_mask_tensor(masks: torch.Tensor, *, name: str) -> torch.Tensor:
    if masks.dim() == 4 and masks.size(1) == 1:
        masks = masks[:, 0]
    elif masks.dim() == 2:
        masks = masks.unsqueeze(0)

    if masks.dim() != 3:
        raise ValueError(f"`{name}` must have shape [N, H, W] or [N, 1, H, W], got {tuple(masks.shape)}.")

    return masks.float()


def compute_sam_alignment_loss(
    pred_masks_list: Sequence[torch.Tensor],
    gt_masks_list: Sequence[torch.Tensor],
    *,
    bce_weight: float = 1.0,
    dice_weight: float = 1.0,
) -> dict[str, torch.Tensor]:
    if len(pred_masks_list) != len(gt_masks_list):
        raise ValueError(
            f"`pred_masks_list` and `gt_masks_list` must have the same length, got "
            f"{len(pred_masks_list)} and {len(gt_masks_list)}."
        )

    ref_tensor = None
    total_group_bce = None
    total_group_dice = None
    total_masks = 0.0

    for group_idx, (pred_masks, gt_masks) in enumerate(zip(pred_masks_list, gt_masks_list, strict=True)):
        pred_masks = _normalize_mask_tensor(pred_masks, name=f"pred_masks_list[{group_idx}]")
        gt_masks = _normalize_mask_tensor(gt_masks, name=f"gt_masks_list[{group_idx}]")

        if pred_masks.shape != gt_masks.shape:
            raise ValueError(
                f"Expected one-to-one ordered SAM supervision for group {group_idx}, got "
                f"`pred_masks.shape={tuple(pred_masks.shape)}` and `gt_masks.shape={tuple(gt_masks.shape)}`."
            )

        if ref_tensor is None:
            ref_tensor = pred_masks
            total_group_bce = pred_masks.new_zeros(())
            total_group_dice = pred_masks.new_zeros(())

        num_group_masks = float(gt_masks.shape[0])
        if num_group_masks <= 0:
            continue

        total_group_bce = total_group_bce + (
            sigmoid_ce_loss(pred_masks, gt_masks, num_masks=num_group_masks) * num_group_masks
        )
        total_group_dice = total_group_dice + (
            dice_loss(pred_masks, gt_masks, num_masks=num_group_masks) * num_group_masks
        )
        total_masks += num_group_masks

    if ref_tensor is None:
        ref_tensor = torch.zeros((), dtype=torch.float32)
        total_group_bce = ref_tensor.clone()
        total_group_dice = ref_tensor.clone()

    if total_masks > 0:
        sam_bce_loss = float(bce_weight) * total_group_bce / (total_masks + 1e-8)
        sam_dice_loss = float(dice_weight) * total_group_dice / (total_masks + 1e-8)
    else:
        sam_bce_loss = ref_tensor.new_zeros(())
        sam_dice_loss = ref_tensor.new_zeros(())

    sam_alignment_loss = sam_bce_loss + sam_dice_loss
    return {
        "sam_bce_loss": sam_bce_loss,
        "sam_dice_loss": sam_dice_loss,
        "sam_alignment_loss": sam_alignment_loss,
    }


def compute_depth_alignment_loss(
    student_feats: torch.Tensor,
    teacher_feats: torch.Tensor,
) -> torch.Tensor:
    student_feats = student_feats.float()
    teacher_feats = teacher_feats.float()
    if student_feats.shape != teacher_feats.shape:
        raise ValueError(
            f"`student_feats` and `teacher_feats` must have the same shape, got "
            f"{tuple(student_feats.shape)} and {tuple(teacher_feats.shape)}."
        )
    return F.mse_loss(student_feats, teacher_feats)


__all__ = [
    "compute_depth_alignment_loss",
    "compute_sam_alignment_loss",
    "dice_loss",
    "sigmoid_ce_loss",
]
