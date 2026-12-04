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

import torch
import torch.nn.functional as F
from torch import nn

from .anchor_losses import compute_depth_alignment_loss
from .quantizer import build_quantizer


DEPTH_START_TOKEN = "<|depth_start|>"
DEPTH_END_TOKEN = "<|depth_end|>"
DEPTH_PAD_TOKEN = "<|depth_pad|>"
DEFAULT_IGNORE_INDEX = -100
_QUANTIZER_STAT_MAP = {
    "codebook_perplexity": "depth_quantizer_codebook_perplexity",
    "usage_fraction": "depth_quantizer_usage_fraction",
    "dead_code_fraction": "depth_quantizer_dead_code_fraction",
}


class DepthBranch(nn.Module):
    def __init__(
        self,
        *,
        hidden_size: int,
        backbones,
        depth_token_id: int,
        depth_start_token_id: int | None = None,
        depth_end_token_id: int | None = None,
        ignore_index: int = DEFAULT_IGNORE_INDEX,
        use_response_only: bool = True,
        teacher_feature_dim: int = 1024,
        quantizer_mode: str = "none",
        quantizer_bottleneck_dim: int | None = None,
        quantizer_codebook_size: int = 128,
        quantizer_commitment_weight: float = 0.25,
        quantizer_codebook_weight: float = 1.0,
        quantizer_entropy_weight: float = 0.0,
        quantizer_warmup_forward_calls: int = 0,
        quantizer_use_residual: bool = True,
        quantizer_use_input_norm: bool = False,
        quantizer_revival_threshold: float = 0.0,
        enable_back_projection: bool = False,
        direct_reinject: bool = False,
        visual_token_id: int | None = None,
        visual_token_append: bool = False,
        projector_minimal: bool = False,
        alignment_mode: str = "mse",
        contrastive_tau: float = 0.07,
        contrastive_queue_size: int = 1024,
        variance_weight: float = 0.0,
        center_ema: bool = True,
        center_momentum: float = 0.99,
    ) -> None:
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.projector_minimal = bool(projector_minimal)
        self.alignment_mode = str(alignment_mode).strip().lower()
        self.contrastive_tau = float(contrastive_tau)
        self.contrastive_queue_size = int(contrastive_queue_size)
        self.variance_weight = float(variance_weight)
        self.center_ema = bool(center_ema)
        self.center_momentum = float(center_momentum)
        self._diag_step = 0
        # Plain-attribute EMA means (NOT buffers -> DDP-safe). Subtracting the shared mean
        # before L2-norm whitens out the dominant "cone" direction, so both the contrastive
        # loss and the cross-image cosine operate on the discriminative residual.
        self._student_mean = None
        self._teacher_mean = None
        self.backbones = backbones
        self.depth_token_id = int(depth_token_id)
        self.depth_start_token_id = None if depth_start_token_id is None else int(depth_start_token_id)
        self.depth_end_token_id = None if depth_end_token_id is None else int(depth_end_token_id)
        self.ignore_index = int(ignore_index)
        self.use_response_only = bool(use_response_only)
        self.teacher_feature_dim = int(teacher_feature_dim)
        self.quantizer_mode = str(quantizer_mode).strip().lower()
        self.enable_back_projection = bool(enable_back_projection)
        self.direct_reinject = bool(direct_reinject)
        self.visual_token_id = None if visual_token_id is None else int(visual_token_id)
        self.visual_token_append = bool(visual_token_append)

        # Non-residual VQ routes information purely through the codebook bottleneck,
        # so the projector takes bottleneck_dim input instead of the full hidden state.
        _vq_non_residual = (self.quantizer_mode == "vq" and not quantizer_use_residual and quantizer_bottleneck_dim)
        projector_input_dim = int(quantizer_bottleneck_dim) if _vq_non_residual else self.hidden_size

        if self.projector_minimal:
            # Minimal depth branch: a single linear probe into teacher space. Fewer params ->
            # less capacity to memorize the low-variance teacher mean (a driver of the
            # cross-image cosine collapse). Kept as an nn.Sequential so `[0].weight` still works.
            self.depth_projector = nn.Sequential(
                nn.Linear(projector_input_dim, self.teacher_feature_dim),
            )
        else:
            self.depth_projector = nn.Sequential(
                nn.Linear(projector_input_dim, projector_input_dim),
                nn.ReLU(inplace=True),
                nn.Linear(projector_input_dim, self.teacher_feature_dim),
                nn.Dropout(0.0),
            )

        # Anti-collapse plumbing (only used when alignment_mode == "contrastive"):
        # a FIFO queue of L2-normalized teacher features acts as MoCo-style negatives, so
        # InfoNCE works even at micro-batch 1 (no cross-rank all-gather needed).
        # IMPORTANT: these are PLAIN attributes, NOT register_buffer -- under DDP the queue and
        # the diagnostic probe grow to different sizes on different ranks, and DDP's default
        # broadcast_buffers=True would try to sync them each forward -> NCCL size-mismatch
        # deadlock. Plain attributes are invisible to DDP. Lazily initialised on first use so
        # they land on the right device/dtype (per-rank queues, no cross-rank sync -- fine).
        self._teacher_queue = None       # [Q, D] lazily created
        self._teacher_queue_ptr = 0
        self._teacher_queue_full = False
        # Diagnostic probe: rolling stack of recent student features (cross-image cosine).
        self._student_probe = None
        self.depth_quantizer = build_quantizer(
            mode=self.quantizer_mode,
            input_dim=self.hidden_size,
            bottleneck_dim=quantizer_bottleneck_dim,
            codebook_size=quantizer_codebook_size,
            commitment_weight=quantizer_commitment_weight,
            codebook_weight=quantizer_codebook_weight,
            entropy_weight=quantizer_entropy_weight,
            warmup_forward_calls=int(quantizer_warmup_forward_calls),
            use_residual=quantizer_use_residual,
            use_input_norm=quantizer_use_input_norm,
            revival_threshold=quantizer_revival_threshold,
        )
        # Back-projection MLP: maps depth group latent → replacement embedding for <|depth_pad|> positions.
        # Trained by a second-pass CE loss; gradients are isolated from depth losses via detach.
        # When direct_reinject=True the last hidden state is used directly — no MLP needed.
        if enable_back_projection and not direct_reinject:
            self.depth_back_projector = nn.Sequential(
                nn.Linear(self.hidden_size, self.hidden_size),
                nn.SiLU(),
                nn.Linear(self.hidden_size, self.hidden_size),
            )
        else:
            self.depth_back_projector = None

    def _ddp_safe_zero_loss(self, reference: torch.Tensor) -> torch.Tensor:
        loss = reference.new_zeros(())
        for parameter in self.parameters():
            if parameter.requires_grad:
                loss = loss + parameter.sum() * 0.0
        return loss

    def _zero_quantizer_stats(self, reference: torch.Tensor) -> dict[str, torch.Tensor]:
        zero = reference.new_zeros(())
        return {value: zero.clone() for value in _QUANTIZER_STAT_MAP.values()}

    def _prefix_quantizer_stats(
        self,
        stats: dict[str, torch.Tensor] | None,
        *,
        reference: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        prefixed = self._zero_quantizer_stats(reference)
        if stats is None:
            return prefixed
        for source_key, target_key in _QUANTIZER_STAT_MAP.items():
            if source_key in stats:
                prefixed[target_key] = stats[source_key]
        return prefixed

    def _extract_contiguous_token_groups(
        self,
        input_ids_row: torch.Tensor,
        hidden_states_row: torch.Tensor,
        *,
        valid_pos_mask_row: torch.Tensor | None = None,
    ) -> list[torch.Tensor]:
        token_positions = torch.nonzero(input_ids_row == self.depth_token_id, as_tuple=False).flatten()
        if valid_pos_mask_row is not None and token_positions.numel() > 0:
            token_positions = token_positions[valid_pos_mask_row.index_select(0, token_positions)]
        if token_positions.numel() == 0:
            return []

        groups = []
        start = 0
        for idx in range(1, token_positions.numel()):
            if int(token_positions[idx].item()) != int(token_positions[idx - 1].item()) + 1:
                group_positions = token_positions[start:idx]
                groups.append(hidden_states_row.index_select(0, group_positions))
                start = idx
        group_positions = token_positions[start:]
        groups.append(hidden_states_row.index_select(0, group_positions))
        return groups

    def _extract_token_groups_from_anchor_spans(
        self,
        input_ids_row: torch.Tensor,
        hidden_states_row: torch.Tensor,
        *,
        valid_pos_mask_row: torch.Tensor | None = None,
    ) -> list[torch.Tensor] | None:
        if self.depth_start_token_id is None or self.depth_end_token_id is None or valid_pos_mask_row is None:
            return None

        seq_len = int(input_ids_row.size(0))
        groups: list[torch.Tensor] = []
        pos = 0
        while pos < seq_len:
            if int(input_ids_row[pos].item()) != self.depth_start_token_id:
                pos += 1
                continue

            end_pos = pos + 1
            while end_pos < seq_len and int(input_ids_row[end_pos].item()) != self.depth_end_token_id:
                end_pos += 1
            if end_pos >= seq_len:
                break

            span_valid = bool(valid_pos_mask_row[pos].item()) or bool(valid_pos_mask_row[end_pos].item())
            if not span_valid and end_pos > pos + 1:
                span_valid = bool(valid_pos_mask_row[pos + 1 : end_pos].any().item())
            if span_valid:
                span_ids = input_ids_row[pos + 1 : end_pos]
                local_depth = torch.nonzero(span_ids == self.depth_token_id, as_tuple=False).flatten()
                if local_depth.numel() > 0:
                    depth_positions = local_depth + (pos + 1)
                    depth_positions = depth_positions[valid_pos_mask_row.index_select(0, depth_positions)]
                    if depth_positions.numel() > 0:
                        groups.append(hidden_states_row.index_select(0, depth_positions))

            pos = end_pos + 1

        return groups

    def extract_depth_token_groups(
        self,
        input_ids_row: torch.Tensor,
        hidden_states_row: torch.Tensor,
        labels_row: torch.Tensor | None = None,
    ) -> list[torch.Tensor]:
        valid_pos_mask_row = None
        if labels_row is not None and self.use_response_only:
            valid_pos_mask_row = labels_row.ne(self.ignore_index)

        span_groups = self._extract_token_groups_from_anchor_spans(
            input_ids_row,
            hidden_states_row,
            valid_pos_mask_row=valid_pos_mask_row,
        )
        if span_groups is not None:
            return span_groups

        return self._extract_contiguous_token_groups(
            input_ids_row,
            hidden_states_row,
            valid_pos_mask_row=valid_pos_mask_row,
        )

    def build_depth_group_latents(self, depth_groups: list[torch.Tensor]) -> torch.Tensor:
        if len(depth_groups) == 0:
            return self.depth_projector[0].weight.new_zeros((0, self.hidden_size))

        pooled_groups = []
        for group_idx, group_hidden_states in enumerate(depth_groups):
            if group_hidden_states.dim() != 2 or int(group_hidden_states.size(0)) <= 0:
                raise ValueError(
                    f"Expected non-empty depth token group with shape [N, H] at index {group_idx}, "
                    f"got {tuple(group_hidden_states.shape)}."
                )
            pooled_groups.append(group_hidden_states.float().mean(dim=0))

        return torch.stack(pooled_groups, dim=0)

    def export_depth_group_latents(
        self,
        *,
        input_ids: torch.Tensor,
        hidden_states: torch.Tensor,
        labels: torch.Tensor | None = None,
    ) -> list[torch.Tensor]:
        exported_latents: list[torch.Tensor] = []
        for sample_idx in range(int(input_ids.size(0))):
            sample_labels = labels[sample_idx] if labels is not None else None
            depth_groups = self.extract_depth_token_groups(input_ids[sample_idx], hidden_states[sample_idx], sample_labels)
            exported_latents.append(self.build_depth_group_latents(depth_groups))
        return exported_latents

    def adapt_depth_group_latents(
        self,
        pooled_latents: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
        if pooled_latents.numel() == 0:
            zero = pooled_latents.new_zeros(())
            return pooled_latents, zero.clone(), self._zero_quantizer_stats(zero)

        quantizer_output = self.depth_quantizer(pooled_latents)
        return (
            quantizer_output.latents,
            quantizer_output.quantizer_loss,
            self._prefix_quantizer_stats(quantizer_output.stats, reference=pooled_latents),
        )

    def project_depth_group_latents(self, adapted_latents: torch.Tensor) -> torch.Tensor:
        if adapted_latents.numel() == 0:
            return self.depth_projector[0].weight.new_zeros((0, self.teacher_feature_dim))
        # Return RAW projected features. Centering (EMA) + L2-normalization for cosine/
        # contrastive happen at loss/diagnostic time (_center_norm) so the queue, positives,
        # and the collapse metric all live in the same centered space.
        return self.depth_projector(adapted_latents.float())

    def build_student_depth_features(self, depth_groups: list[torch.Tensor]) -> torch.Tensor:
        pooled_latents = self.build_depth_group_latents(depth_groups)
        adapted_latents, _, _ = self.adapt_depth_group_latents(pooled_latents)
        return self.project_depth_group_latents(adapted_latents)

    def _load_sample_images(self, sample_images) -> list:
        if sample_images is None:
            return []
        if isinstance(sample_images, (str, os.PathLike)) or not isinstance(sample_images, (list, tuple)):
            items = [sample_images]
        else:
            items = list(sample_images)

        loaded = []
        for item in items:
            if isinstance(item, (str, os.PathLike)):
                from PIL import Image

                with Image.open(os.fspath(item)) as image:
                    loaded.append(image.convert("RGB"))
            elif hasattr(item, "convert"):
                loaded.append(item.convert("RGB"))
            else:
                loaded.append(item)
        return loaded

    def build_teacher_depth_features(self, images, *, device: torch.device) -> torch.Tensor:
        teacher_features = []
        for image_idx, image in enumerate(images):
            teacher_feature = self.backbones.get_depth_teacher_feature(image)
            if not torch.is_tensor(teacher_feature):
                teacher_feature = torch.as_tensor(teacher_feature)
            teacher_feature = teacher_feature.to(device=device, dtype=torch.float32)
            if teacher_feature.dim() != 1:
                raise ValueError(
                    f"Expected one teacher depth feature vector per image, got shape "
                    f"{tuple(teacher_feature.shape)} at image index {image_idx}."
                )
            teacher_features.append(teacher_feature)

        if len(teacher_features) == 0:
            return torch.zeros((0, self.teacher_feature_dim), dtype=torch.float32, device=device)

        teacher_features = torch.stack(teacher_features, dim=0)
        if int(teacher_features.size(-1)) != self.teacher_feature_dim:
            raise ValueError(
                f"Expected teacher depth features with dim {self.teacher_feature_dim}, got "
                f"{int(teacher_features.size(-1))}."
            )
        return teacher_features

    def _find_depth_pad_positions_per_group(
        self,
        input_ids_row: torch.Tensor,
        labels_row: torch.Tensor | None = None,
    ) -> list[torch.Tensor]:
        """Return per-group <|depth_pad|> position tensors, mirroring extract_depth_token_groups."""
        valid_pos_mask_row = None
        if labels_row is not None and self.use_response_only:
            valid_pos_mask_row = labels_row.ne(self.ignore_index)

        if self.depth_start_token_id is None or self.depth_end_token_id is None or valid_pos_mask_row is None:
            token_positions = torch.nonzero(input_ids_row == self.depth_token_id, as_tuple=False).flatten()
            if valid_pos_mask_row is not None and token_positions.numel() > 0:
                token_positions = token_positions[valid_pos_mask_row.index_select(0, token_positions)]
            if token_positions.numel() == 0:
                return []
            groups_pos: list[torch.Tensor] = []
            start = 0
            for idx in range(1, token_positions.numel()):
                if int(token_positions[idx].item()) != int(token_positions[idx - 1].item()) + 1:
                    groups_pos.append(token_positions[start:idx])
                    start = idx
            groups_pos.append(token_positions[start:])
            return groups_pos

        seq_len = int(input_ids_row.size(0))
        groups_pos: list[torch.Tensor] = []
        pos = 0
        while pos < seq_len:
            if int(input_ids_row[pos].item()) != self.depth_start_token_id:
                pos += 1
                continue
            end_pos = pos + 1
            while end_pos < seq_len and int(input_ids_row[end_pos].item()) != self.depth_end_token_id:
                end_pos += 1
            if end_pos >= seq_len:
                break

            span_valid = bool(valid_pos_mask_row[pos].item()) or bool(valid_pos_mask_row[end_pos].item())
            if not span_valid and end_pos > pos + 1:
                span_valid = bool(valid_pos_mask_row[pos + 1 : end_pos].any().item())
            if not span_valid and pos > 0:
                span_valid = bool(valid_pos_mask_row[pos - 1].item())

            if span_valid:
                span_ids = input_ids_row[pos + 1 : end_pos]
                local_depth = torch.nonzero(span_ids == self.depth_token_id, as_tuple=False).flatten()
                if local_depth.numel() > 0:
                    depth_positions = local_depth + (pos + 1)
                    if depth_positions.numel() > 0:
                        groups_pos.append(depth_positions)

            pos = end_pos + 1

        return groups_pos

    def _find_visual_token_positions_per_group(
        self,
        input_ids_row: torch.Tensor,
        pad_positions_list: list[torch.Tensor],
    ) -> list[torch.Tensor | None]:
        """Return per-group <|visual_token|> position tensors immediately after each <|depth_end|>.

        For a group with N pad positions [p0, ..., p_{N-1}], the visual tokens are expected at
        [p_{N-1}+2, ..., p_{N-1}+1+N] (skipping <|depth_end|> at p_{N-1}+1).
        Returns None for a group if the expected positions don't contain visual_token_id.
        """
        if self.visual_token_id is None:
            return [None] * len(pad_positions_list)
        seq_len = int(input_ids_row.size(0))
        result: list[torch.Tensor | None] = []
        for pad_positions in pad_positions_list:
            if pad_positions.numel() == 0:
                result.append(None)
                continue
            N = int(pad_positions.numel())
            last_pad = int(pad_positions[-1].item())
            vt_start = last_pad + 2  # last_pad+1 is <|depth_end|>; visual tokens start here
            vt_end = vt_start + N
            if vt_end > seq_len:
                result.append(None)
                continue
            vt_ids = input_ids_row[vt_start:vt_end]
            if not bool((vt_ids == self.visual_token_id).all().item()):
                result.append(None)
                continue
            result.append(torch.arange(vt_start, vt_end, dtype=torch.long))
        return result

    def extract_depth_back_projections(
        self,
        input_ids: torch.Tensor,
        hidden_states: torch.Tensor,
        labels: torch.Tensor | None = None,
    ) -> list[list[tuple[torch.Tensor, torch.Tensor]]]:
        """For each sample return a list of (injection_positions [N], back_proj [N, H]) per depth group.

        When visual_token_append=True the injection targets are the <|visual_token|> positions
        immediately after each <|depth_end|>; otherwise they are the <|depth_pad|> positions.
        Returns empty per-sample lists when enable_back_projection is False.
        """
        if not self.enable_back_projection:
            return [[] for _ in range(int(input_ids.size(0)))]

        result: list[list[tuple[torch.Tensor, torch.Tensor]]] = []
        for sample_idx in range(int(input_ids.size(0))):
            sample_labels = labels[sample_idx] if labels is not None else None
            pad_positions_list = self._find_depth_pad_positions_per_group(
                input_ids[sample_idx], sample_labels
            )

            if self.visual_token_append:
                vt_positions_list = self._find_visual_token_positions_per_group(
                    input_ids[sample_idx], pad_positions_list
                )
            else:
                vt_positions_list = [None] * len(pad_positions_list)

            sample_result: list[tuple[torch.Tensor, torch.Tensor]] = []

            if self.direct_reinject:
                for pad_positions, vt_positions in zip(pad_positions_list, vt_positions_list, strict=True):
                    back_proj = hidden_states[sample_idx][pad_positions].detach().float()  # [N, H]
                    injection_positions = vt_positions if (self.visual_token_append and vt_positions is not None) else pad_positions
                    sample_result.append((injection_positions, back_proj))
            else:
                depth_groups = self.extract_depth_token_groups(
                    input_ids[sample_idx], hidden_states[sample_idx], sample_labels
                )
                if len(pad_positions_list) != len(depth_groups):
                    result.append([])
                    continue
                for pad_positions, vt_positions, group_hs in zip(pad_positions_list, vt_positions_list, depth_groups, strict=True):
                    pooled = group_hs.float().mean(dim=0, keepdim=True)  # [1, H]
                    back_proj = self.depth_back_projector(pooled.detach())  # [1, H]
                    injection_positions = vt_positions if (self.visual_token_append and vt_positions is not None) else pad_positions
                    sample_result.append((injection_positions, back_proj))

            result.append(sample_result)
        return result

    @torch.no_grad()
    def _dequeue_enqueue_teacher(self, teacher_norm: torch.Tensor) -> torch.Tensor:
        """Return current queue (negatives) then push teacher_norm into the FIFO."""
        q = max(1, self.contrastive_queue_size)
        if self._teacher_queue is None:
            queue = torch.randn(q, self.teacher_feature_dim, device=teacher_norm.device, dtype=teacher_norm.dtype)
            self._teacher_queue = queue / queue.norm(dim=-1, keepdim=True).clamp_min(1e-6)
            self._teacher_queue_ptr = 0
            self._teacher_queue_full = False
        queue = self._teacher_queue
        negatives = queue.clone()
        n = int(teacher_norm.size(0))
        if n > 0:
            ptr = int(self._teacher_queue_ptr)
            if n >= q:
                queue.copy_(teacher_norm[-q:])
                self._teacher_queue_ptr = 0
                self._teacher_queue_full = True
            else:
                end = ptr + n
                if end <= q:
                    queue[ptr:end] = teacher_norm
                else:
                    first = q - ptr
                    queue[ptr:] = teacher_norm[:first]
                    queue[: end - q] = teacher_norm[first:]
                    self._teacher_queue_full = True
                self._teacher_queue_ptr = end % q
                if self._teacher_queue_ptr == 0:
                    self._teacher_queue_full = True
        return negatives

    def _center_norm(self, feats: torch.Tensor, which: str, update: bool) -> torch.Tensor:
        """Subtract the running EMA mean (whiten out the shared cone direction) then
        L2-normalize. `update` controls whether the EMA mean is advanced (True at loss time,
        False for the read-only diagnostic so the mean isn't double-stepped)."""
        feats = feats.float()
        if self.center_ema:
            attr = "_student_mean" if which == "student" else "_teacher_mean"
            mean = getattr(self, attr)
            if update:
                with torch.no_grad():
                    batch_mean = feats.mean(dim=0).detach()
                    if mean is None:
                        mean = batch_mean.clone()
                    else:
                        m = self.center_momentum
                        mean = m * mean + (1.0 - m) * batch_mean
                    setattr(self, attr, mean)
            if mean is not None:
                feats = feats - mean  # mean is detached -> just a constant shift on the grad
        return feats / feats.norm(dim=-1, keepdim=True).clamp_min(1e-6)

    def _compute_alignment(self, student: torch.Tensor, teacher: torch.Tensor) -> torch.Tensor:
        if self.alignment_mode == "mse":
            return compute_depth_alignment_loss(student, teacher)

        teacher_norm = self._center_norm(teacher, "teacher", update=True)
        student_norm = self._center_norm(student, "student", update=True)

        if self.alignment_mode == "cosine":
            return (1.0 - (student_norm * teacher_norm).sum(dim=-1)).mean()

        # contrastive: MoCo-style InfoNCE. Positive = matching teacher; negatives = queued
        # teacher features from earlier steps (works at micro-batch 1). Gradient flows only
        # through the student; teacher/queue are detached. This EXPLICITLY punishes collapse:
        # identical student features cannot separate their own image from the queue.
        tau = max(1e-4, self.contrastive_tau)
        negatives = self._dequeue_enqueue_teacher(teacher_norm.detach())  # [Q, D]
        pos = (student_norm * teacher_norm.detach()).sum(dim=-1, keepdim=True)  # [G, 1]
        neg = student_norm @ negatives.t().to(student_norm.dtype)  # [G, Q]
        logits = torch.cat([pos, neg], dim=1) / tau  # [G, 1+Q]
        target = torch.zeros(logits.size(0), dtype=torch.long, device=logits.device)
        loss = F.cross_entropy(logits, target)

        if self.variance_weight > 0.0 and student_norm.size(0) > 1:
            # VICReg-style variance hinge: each feature dim should vary across the batch.
            std = student_norm.std(dim=0)
            loss = loss + self.variance_weight * torch.relu(1.0 - std).mean()
        return loss

    @torch.no_grad()
    def _log_collapse_diagnostic(self, student: torch.Tensor, teacher: torch.Tensor) -> None:
        """Rolling cross-image cosine of student (and teacher) depth features -- the
        acceptance metric for the collapse fix. Printed to stderr every 50 forward calls."""
        self._diag_step += 1
        # Center+normalize in the SAME space the loss uses (read-only: update=False), so the
        # metric reflects the collapse of the discriminative residual, not the raw features.
        s = self._center_norm(student.detach(), "student", update=False)
        probe = self._student_probe
        if probe is None or probe.numel() == 0:
            probe = s
        else:
            probe = torch.cat([probe, s], dim=0)[-256:]
        self._student_probe = probe
        if self._diag_step % 50 != 0 or probe.size(0) < 2:
            return
        sim = probe @ probe.t()
        m = ~torch.eye(probe.size(0), dtype=torch.bool, device=probe.device)
        s_xcos = float(sim[m].mean().item())
        t = self._center_norm(teacher.detach(), "teacher", update=False)
        t_xcos = float("nan")
        if t.size(0) > 1:
            tsim = t @ t.t()
            tm = ~torch.eye(t.size(0), dtype=torch.bool, device=t.device)
            t_xcos = float(tsim[tm].mean().item())
        import sys
        print(
            f"[depth-diag] step~{self._diag_step} mode={self.alignment_mode} "
            f"student_xcos={s_xcos:.4f} teacher_xcos={t_xcos:.4f} probe_n={probe.size(0)}",
            file=sys.stderr, flush=True,
        )

    def forward(
        self,
        *,
        input_ids: torch.Tensor,
        hidden_states: torch.Tensor,
        images,
        labels: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        zero = hidden_states.new_zeros(())
        student_features = []
        teacher_features = []
        depth_active = zero.clone()
        depth_quantizer_loss = zero.clone()
        depth_quantizer_stats = self._zero_quantizer_stats(zero)
        quantizer_weight = 0.0

        for sample_idx in range(int(input_ids.size(0))):
            sample_labels = labels[sample_idx] if labels is not None else None
            depth_groups = self.extract_depth_token_groups(input_ids[sample_idx], hidden_states[sample_idx], sample_labels)
            if len(depth_groups) == 0:
                continue

            sample_images = []
            if images is not None and sample_idx < len(images):
                sample_images = self._load_sample_images(images[sample_idx])
            if len(sample_images) == 0:
                raise ValueError(f"Depth branch received token groups but no images for sample {sample_idx}.")
            if len(depth_groups) != len(sample_images):
                raise ValueError(
                    f"Depth token group count must match image count for sample {sample_idx}, got "
                    f"{len(depth_groups)} groups and {len(sample_images)} images."
                )

            pooled_latents = self.build_depth_group_latents(depth_groups)
            adapted_latents, sample_quantizer_loss, sample_quantizer_stats = self.adapt_depth_group_latents(pooled_latents)
            sample_student = self.project_depth_group_latents(adapted_latents)
            sample_teacher = self.build_teacher_depth_features(sample_images, device=sample_student.device)
            student_features.append(sample_student)
            teacher_features.append(sample_teacher)
            depth_active = depth_active + 1.0
            sample_weight = float(max(1, int(adapted_latents.size(0))))
            depth_quantizer_loss = depth_quantizer_loss + sample_quantizer_loss * sample_weight
            for key in depth_quantizer_stats:
                depth_quantizer_stats[key] = depth_quantizer_stats[key] + sample_quantizer_stats[key] * sample_weight
            quantizer_weight += sample_weight

        if len(student_features) == 0:
            zero_loss = self._ddp_safe_zero_loss(zero)
            output = {
                "depth_alignment_loss": zero_loss.clone(),
                "depth_quantizer_loss": zero_loss.clone(),
                "depth_active": zero.clone(),
            }
            output.update(self._zero_quantizer_stats(zero_loss))
            return output

        student_stack = torch.cat(student_features, dim=0)
        teacher_stack = torch.cat(teacher_features, dim=0)
        alignment_loss = self._compute_alignment(student_stack, teacher_stack)
        self._log_collapse_diagnostic(student_stack, teacher_stack)
        output = {
            "depth_alignment_loss": alignment_loss,
            "depth_quantizer_loss": depth_quantizer_loss / max(1.0, quantizer_weight),
            "depth_active": depth_active,
        }
        for key, value in depth_quantizer_stats.items():
            output[key] = value / max(1.0, quantizer_weight)
        return output


__all__ = [
    "DEFAULT_IGNORE_INDEX",
    "DEPTH_END_TOKEN",
    "DEPTH_PAD_TOKEN",
    "DEPTH_START_TOKEN",
    "DepthBranch",
]
