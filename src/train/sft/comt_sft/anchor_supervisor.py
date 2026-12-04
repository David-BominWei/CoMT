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

import torch
from torch import nn


class PointerHead(nn.Module):
    """v49 pointer-reference resolution (pointer-network style): scaled dot-product between the
    hidden state at a <point> token (query) and each prior SAM anchor span's mean pad hidden
    (keys). Trained with CE over prior anchors against `v49_pointer_tag_idx` targets; at
    inference the argmax key is the resolved referent (used by the future injection rung)."""

    def __init__(self, hidden_size: int, head_dim: int = 256) -> None:
        super().__init__()
        self.q_proj = nn.Linear(int(hidden_size), int(head_dim))
        self.k_proj = nn.Linear(int(hidden_size), int(head_dim))
        self.scale = float(head_dim) ** -0.5

    def forward(self, query_hs: torch.Tensor, key_hs: torch.Tensor) -> torch.Tensor:
        # BATCHED: exactly one q_proj + one k_proj call per training step (multiple separate
        # forwards through DDP-hooked params trip "marked ready twice" under
        # find_unused_parameters). query_hs: (n_ptr, d); key_hs: (n_anchor, d).
        dtype = self.q_proj.weight.dtype
        q = self.q_proj(query_hs.to(dtype))          # (n_ptr, head_dim)
        k = self.k_proj(key_hs.to(dtype))            # (n_anchor, head_dim)
        return (q @ k.t()).float() * self.scale      # (n_ptr, n_anchor) logits


class PointerProjector(nn.Module):
    """v70_fixed: teacher-forced <point> pointer via FEATURE-REGRESSION (replaces PointerHead
    classification). Projects a <point> token's hidden through an MLP and cosine-aligns it to its
    target SAM span's MEAN pad hidden (detached teacher). I.e. the <point> token learns to predict
    its referenced object's glimpse feature — no <point_pad> carriers, no re-injection."""

    def __init__(self, hidden_size: int, mlp_hidden: int = 0) -> None:
        super().__init__()
        h = int(mlp_hidden) if mlp_hidden and int(mlp_hidden) > 0 else int(hidden_size)
        self.net = nn.Sequential(
            nn.Linear(int(hidden_size), h),
            nn.GELU(),
            nn.Linear(h, int(hidden_size)),
        )

    def forward(self, query_hs: torch.Tensor) -> torch.Tensor:
        dtype = self.net[0].weight.dtype
        return self.net(query_hs.to(dtype))          # (n_ptr, hidden_size)


class AnchorSupervisor(nn.Module):
    def __init__(
        self,
        *,
        sam_branch: nn.Module | None = None,
        depth_branch: nn.Module | None = None,
        pointer_head: nn.Module | None = None,
        pointer_projector: nn.Module | None = None,
        sam_quantizer_loss_weight: float = 0.0,
        sam_prompt_distill_loss_weight: float = 0.0,
        depth_quantizer_loss_weight: float = 0.0,
    ) -> None:
        super().__init__()
        self.sam_branch = sam_branch
        self.depth_branch = depth_branch
        self.pointer_head = pointer_head
        self.pointer_projector = pointer_projector
        self.sam_quantizer_loss_weight = float(sam_quantizer_loss_weight)
        self.sam_prompt_distill_loss_weight = float(sam_prompt_distill_loss_weight)
        self.depth_quantizer_loss_weight = float(depth_quantizer_loss_weight)

    @staticmethod
    def _detach_if_disabled(loss_tensor: torch.Tensor, weight: float) -> torch.Tensor:
        if weight > 0.0 or not torch.is_tensor(loss_tensor):
            return loss_tensor
        return loss_tensor.detach()

    def _zero_output(self, hidden_states: torch.Tensor) -> dict[str, torch.Tensor]:
        zero = hidden_states.new_zeros(())
        return {
            "sam_bce_loss": zero.clone(),
            "sam_dice_loss": zero.clone(),
            "sam_alignment_loss": zero.clone(),
            "sam_empty_loss": zero.clone(),
            "sam_empty_active": zero.clone(),
            "sam_quantizer_loss": zero.clone(),
            "sam_prompt_distill_loss": zero.clone(),
            "depth_alignment_loss": zero.clone(),
            "depth_quantizer_loss": zero.clone(),
            "object_depth_loss": zero.clone(),
            "object_depth_active": zero.clone(),
            "dino_loss": zero.clone(),
            "dino_active": zero.clone(),
            "gist_dino_loss": zero.clone(),
            "gist_dino_active": zero.clone(),
            "gist_depth_loss": zero.clone(),
            "gist_depth_active": zero.clone(),
            "sam_active": zero.clone(),
            "depth_active": zero.clone(),
            "pointer_ref_loss": zero.clone(),
            "pointer_ref_n": zero.clone(),
            "pointer_ref_correct": zero.clone(),
        }

    @staticmethod
    def _find_sam_spans_row(ids_row, start_id, end_id, valid_mask):
        """Per-row SAM anchor pad spans in text order -> list of (first_pos, position_tensor)."""
        spans = []
        seq_len = int(ids_row.size(0))
        pos = 0
        while pos < seq_len:
            if int(ids_row[pos].item()) != start_id:
                pos += 1
                continue
            end_pos = pos + 1
            while end_pos < seq_len and int(ids_row[end_pos].item()) != end_id:
                end_pos += 1
            if end_pos >= seq_len:
                break
            ok = True
            if valid_mask is not None:
                ok = bool(valid_mask[pos].item()) or bool(valid_mask[end_pos].item())
                if not ok and end_pos > pos + 1:
                    ok = bool(valid_mask[pos + 1 : end_pos].any().item())
                if not ok and pos > 0:
                    ok = bool(valid_mask[pos - 1].item())
            if ok and end_pos > pos + 1:
                spans.append((pos, torch.arange(pos + 1, end_pos, device=ids_row.device)))
            pos = end_pos + 1
        return spans

    def _pointer_reference_loss(
        self,
        input_ids: torch.Tensor,
        hidden_states: torch.Tensor,
        labels: torch.Tensor | None,
        pointer_targets,
        pointer_token_id: int,
    ):
        """v49 pointer-reference CE, computed INSIDE the (DDP-wrapped) supervisor forward.
        One batched pointer-head call per step. Returns (loss|None, n, n_correct)."""
        sam = self.sam_branch
        start_id = getattr(sam, "sam_start_token_id", None)
        end_id = getattr(sam, "sam_end_token_id", None)
        if self.pointer_head is None or sam is None or start_id is None or end_id is None:
            return None, 0, 0
        q_hs, k_hs, entries = [], [], []
        total_keys = 0
        for row in range(int(input_ids.size(0))):
            targets = pointer_targets[row] if row < len(pointer_targets) else None
            if not targets:
                continue
            ids_row = input_ids[row]
            h_row = hidden_states[row]
            valid = labels[row].ne(-100) if labels is not None else None
            spans = self._find_sam_spans_row(ids_row, int(start_id), int(end_id), valid)
            if not spans:
                continue
            ppos = torch.nonzero(ids_row == pointer_token_id, as_tuple=False).flatten()
            if valid is not None:
                ppos = ppos[valid[ppos]]
            n = min(int(ppos.numel()), len(targets))
            if n == 0:
                continue
            span_first = [s[0] for s in spans]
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
            k_hs.extend(h_row.index_select(0, s[1]).mean(dim=0) for s in spans)
            total_keys += len(spans)
            for t, p in row_entries:
                entries.append((off, len(spans), t, p, span_first))
                q_hs.append(h_row[p])
        if not entries:
            return None, 0, 0
        logits_all = self.pointer_head(torch.stack(q_hs), torch.stack(k_hs))
        mask = logits_all.new_full(logits_all.shape, float("-inf"))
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

    def _pointer_projection_loss(
        self, input_ids, hidden_states, labels, pointer_targets, pointer_token_id
    ):
        """v70_fixed: project each <point> hidden through pointer_projector and cosine-align it with
        its TARGET SAM span's MEAN pad hidden (detached teacher). One batched projector call per step.
        Same (point -> target-span) mapping as the classification path. Returns (loss|None, n, 0)."""
        sam = self.sam_branch
        start_id = getattr(sam, "sam_start_token_id", None)
        end_id = getattr(sam, "sam_end_token_id", None)
        if self.pointer_projector is None or sam is None or start_id is None or end_id is None:
            return None, 0, 0
        q_hs, tgt_hs = [], []
        for row in range(int(input_ids.size(0))):
            targets = pointer_targets[row] if row < len(pointer_targets) else None
            if not targets:
                continue
            ids_row = input_ids[row]
            h_row = hidden_states[row]
            valid = labels[row].ne(-100) if labels is not None else None
            spans = self._find_sam_spans_row(ids_row, int(start_id), int(end_id), valid)
            if not spans:
                continue
            ppos = torch.nonzero(ids_row == pointer_token_id, as_tuple=False).flatten()
            if valid is not None:
                ppos = ppos[valid[ppos]]
            n = min(int(ppos.numel()), len(targets))
            for i in range(n):
                t = int(targets[i])
                p = int(ppos[i].item())
                if t < 0 or t >= len(spans) or spans[t][0] >= p:
                    continue  # target span must exist and precede the point
                q_hs.append(h_row[p])
                tgt_hs.append(h_row.index_select(0, spans[t][1]).mean(dim=0).detach())
        if not q_hs:
            return None, 0, 0
        q = torch.stack(q_hs)
        tgt = torch.stack(tgt_hs)
        proj = self.pointer_projector(q)
        loss = (1.0 - torch.nn.functional.cosine_similarity(proj.float(), tgt.float(), dim=-1)).mean()
        return loss, len(q_hs), 0

    @staticmethod
    def _empty_visual_latents(hidden_states: torch.Tensor) -> list[torch.Tensor]:
        batch_size = int(hidden_states.size(0))
        hidden_size = int(hidden_states.size(-1))
        return [hidden_states.new_zeros((0, hidden_size)) for _ in range(batch_size)]

    def forward(
        self,
        *,
        input_ids: torch.Tensor,
        hidden_states: torch.Tensor,
        images,
        labels: torch.Tensor | None = None,
        sam3_segment_prompts=None,
        sam3_precomputed_masks_file=None,
        export_visual_thoughts: bool = False,
        export_back_projections: bool = False,
        pointer_targets=None,
        pointer_token_id: int | None = None,
    ) -> dict[str, torch.Tensor]:
        output = self._zero_output(hidden_states)
        if export_visual_thoughts:
            output["visual_sam_latents"] = self._empty_visual_latents(hidden_states)
            output["visual_depth_latents"] = self._empty_visual_latents(hidden_states)

        if self.pointer_projector is not None and pointer_targets is not None and pointer_token_id is not None:
            # v70_fixed: feature-regression pointer (projector -> cosine to target SAM-mean). Reuses the
            # pointer_ref_loss output key so the trainer's pointer_loss_weight wiring is unchanged.
            ptr_loss, ptr_n, ptr_correct = self._pointer_projection_loss(
                input_ids, hidden_states, labels, pointer_targets, int(pointer_token_id)
            )
            if ptr_loss is not None:
                output["pointer_ref_loss"] = ptr_loss
                output["pointer_ref_n"] = hidden_states.new_tensor(float(ptr_n))
                output["pointer_ref_correct"] = hidden_states.new_tensor(float(ptr_correct))
        elif self.pointer_head is not None and pointer_targets is not None and pointer_token_id is not None:
            ptr_loss, ptr_n, ptr_correct = self._pointer_reference_loss(
                input_ids, hidden_states, labels, pointer_targets, int(pointer_token_id)
            )
            if ptr_loss is not None:
                output["pointer_ref_loss"] = ptr_loss
                output["pointer_ref_n"] = hidden_states.new_tensor(float(ptr_n))
                output["pointer_ref_correct"] = hidden_states.new_tensor(float(ptr_correct))

        if self.sam_branch is not None:
            sam_output = self.sam_branch(
                input_ids=input_ids,
                hidden_states=hidden_states,
                labels=labels,
                images=images,
                sam3_segment_prompts=sam3_segment_prompts,
                sam3_precomputed_masks_file=sam3_precomputed_masks_file,
            )
            output["sam_bce_loss"] = sam_output["sam_bce_loss"]
            output["sam_dice_loss"] = sam_output["sam_dice_loss"]
            output["sam_alignment_loss"] = sam_output["sam_alignment_loss"]
            output["sam_quantizer_loss"] = sam_output.get("sam_quantizer_loss", output["sam_quantizer_loss"])
            output["sam_prompt_distill_loss"] = sam_output.get(
                "sam_prompt_distill_loss",
                output["sam_prompt_distill_loss"],
            )
            output["sam_quantizer_loss"] = self._detach_if_disabled(
                output["sam_quantizer_loss"],
                self.sam_quantizer_loss_weight,
            )
            output["sam_prompt_distill_loss"] = self._detach_if_disabled(
                output["sam_prompt_distill_loss"],
                self.sam_prompt_distill_loss_weight,
            )
            output["sam_active"] = sam_output["sam_active"]
            # v86 <|sam_empty|>. This dict is forwarded key by key, so a branch loss that is not
            # named here is silently dropped -- the branch computes it and nothing ever sees it.
            output["sam_empty_loss"] = sam_output.get("sam_empty_loss", output["sam_empty_loss"])
            output["sam_empty_active"] = sam_output.get("sam_empty_active", output["sam_empty_active"])
            output["object_depth_loss"] = sam_output.get("object_depth_loss", output["object_depth_loss"])
            output["object_depth_active"] = sam_output.get("object_depth_active", output["object_depth_active"])
            output["dino_loss"] = sam_output.get("dino_loss", output["dino_loss"])
            output["dino_active"] = sam_output.get("dino_active", output["dino_active"])
            output["gist_dino_loss"] = sam_output.get("gist_dino_loss", output["gist_dino_loss"])
            output["gist_dino_active"] = sam_output.get("gist_dino_active", output["gist_dino_active"])
            output["gist_depth_loss"] = sam_output.get("gist_depth_loss", output["gist_depth_loss"])
            output["gist_depth_active"] = sam_output.get("gist_depth_active", output["gist_depth_active"])
            for key, value in sam_output.items():
                if key.startswith("sam_quantizer_") and key != "sam_quantizer_loss":
                    output[key] = value
            if export_visual_thoughts:
                output["visual_sam_latents"] = self.sam_branch.export_sam_slot_latents(
                    input_ids=input_ids,
                    hidden_states=hidden_states,
                    labels=labels,
                )
            if export_back_projections:
                output["sam_back_projections"] = self.sam_branch.extract_sam_back_projections(
                    input_ids=input_ids,
                    hidden_states=hidden_states,
                    labels=labels,
                )

        if self.depth_branch is not None:
            depth_output = self.depth_branch(
                input_ids=input_ids,
                hidden_states=hidden_states,
                labels=labels,
                images=images,
            )
            output["depth_alignment_loss"] = depth_output["depth_alignment_loss"]
            output["depth_quantizer_loss"] = depth_output.get("depth_quantizer_loss", output["depth_quantizer_loss"])
            output["depth_quantizer_loss"] = self._detach_if_disabled(
                output["depth_quantizer_loss"],
                self.depth_quantizer_loss_weight,
            )
            output["depth_active"] = depth_output["depth_active"]
            for key, value in depth_output.items():
                if key.startswith("depth_quantizer_") and key != "depth_quantizer_loss":
                    output[key] = value
            if export_visual_thoughts:
                output["visual_depth_latents"] = self.depth_branch.export_depth_group_latents(
                    input_ids=input_ids,
                    hidden_states=hidden_states,
                    labels=labels,
                )
            if export_back_projections:
                output["depth_back_projections"] = self.depth_branch.extract_depth_back_projections(
                    input_ids=input_ids,
                    hidden_states=hidden_states,
                    labels=labels,
                )

        return output


__all__ = ["AnchorSupervisor"]
