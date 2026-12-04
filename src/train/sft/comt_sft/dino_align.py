# Copyright 2025 the LlamaFactory team.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
"""Per-object DINOv2 alignment with a structural anti-collapse guard.

Shared by both DINO integration approaches:
  - Approach A: a dedicated DINO slot (own <|dino_pad|> span per object)  -> DinoBranch
  - Approach B: a head on the existing SAM slot latent                    -> SamBranch.dino_head

Why this does NOT repeat the depth-token collapse (xcos 0.81-0.91):
The depth branch aligned ONE global CLS feature per image, so nothing forced different images
apart except a weak cross-step InfoNCE the student could game with an anisotropic cone. Here the
signal is PER-OBJECT and the InfoNCE positive for object i is contrasted against the OTHER objects
IN THE SAME IMAGE (siblings) plus a MoCo queue. Collapse is structurally unminimizable: if every
object produced the same feature it could not separate itself from its own siblings, so the loss
cannot go down. On top of that we keep the depth fix's EMA feature-centering (whitens the shared
"cone" direction) and the live cross-object-cosine diagnostic as the acceptance metric.
"""
import sys

import torch
import torch.nn.functional as F
from torch import nn


class DinoAligner(nn.Module):
    def __init__(
        self,
        *,
        feature_dim: int = 1024,
        tau: float = 0.07,
        queue_size: int = 4096,
        center_ema: bool = True,
        center_momentum: float = 0.99,
        diag_name: str = "dino",
    ) -> None:
        super().__init__()
        self.feature_dim = int(feature_dim)
        self.tau = max(1e-4, float(tau))
        self.queue_size = max(1, int(queue_size))
        self.center_ema = bool(center_ema)
        self.center_momentum = float(center_momentum)
        self.diag_name = str(diag_name)
        # PLAIN attributes (NOT register_buffer): under DDP the queue/probe grow to different sizes
        # per rank and broadcast_buffers=True would try to sync them -> NCCL size-mismatch deadlock.
        # Lazily created on the right device; per-rank, no cross-rank sync (fine for negatives).
        self._student_mean = None
        self._teacher_mean = None
        self._teacher_queue = None
        self._teacher_queue_ptr = 0
        self._student_probe = None
        self._diag_step = 0

    def _center_norm(self, feats: torch.Tensor, which: str, update: bool) -> torch.Tensor:
        """Subtract the running EMA mean (whiten the shared cone direction) then L2-normalize."""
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
                feats = feats - mean
        return feats / feats.norm(dim=-1, keepdim=True).clamp_min(1e-6)

    @torch.no_grad()
    def _dequeue_enqueue(self, teacher_norm: torch.Tensor) -> torch.Tensor:
        """Return the current queue (negatives), then push teacher_norm into the FIFO."""
        q = self.queue_size
        if self._teacher_queue is None:
            queue = torch.randn(q, self.feature_dim, device=teacher_norm.device, dtype=teacher_norm.dtype)
            self._teacher_queue = queue / queue.norm(dim=-1, keepdim=True).clamp_min(1e-6)
            self._teacher_queue_ptr = 0
        queue = self._teacher_queue
        negatives = queue.clone()
        n = int(teacher_norm.size(0))
        if n > 0:
            ptr = int(self._teacher_queue_ptr)
            if n >= q:
                queue.copy_(teacher_norm[-q:])
                self._teacher_queue_ptr = 0
            else:
                end = ptr + n
                if end <= q:
                    queue[ptr:end] = teacher_norm
                else:
                    first = q - ptr
                    queue[ptr:] = teacher_norm[:first]
                    queue[: end - q] = teacher_norm[first:]
                self._teacher_queue_ptr = end % q
        return negatives

    def align(
        self,
        student_per_image: list[torch.Tensor],
        teacher_per_image: list[torch.Tensor],
    ) -> torch.Tensor:
        """Within-image InfoNCE across a micro-batch.

        student_per_image / teacher_per_image: lists (one entry per image) of [Ni, D] tensors,
        object order matched. Student carries gradient; teacher is detached.
        For image i, object k: positive = teacher_{i,k}; negatives = sibling teachers {j != k in
        image i} + the MoCo queue. Returns a scalar loss.
        """
        students = [s for s in student_per_image if s is not None and s.numel() > 0]
        teachers = [t for t in teacher_per_image if t is not None and t.numel() > 0]
        if len(students) == 0:
            return None

        # Center+normalize over ALL objects in the micro-batch (stable EMA), advancing the mean once.
        student_cat = torch.cat(students, dim=0)
        teacher_cat = torch.cat(teachers, dim=0).detach()
        student_norm_all = self._center_norm(student_cat, "student", update=True)
        teacher_norm_all = self._center_norm(teacher_cat, "teacher", update=True)

        # Queue negatives are shared across the micro-batch (snapshot BEFORE enqueue).
        negatives = self._dequeue_enqueue(teacher_norm_all.detach())  # [Q, D]

        losses = []
        off = 0
        for s in students:
            n = int(s.size(0))
            s_norm = student_norm_all[off:off + n]          # [n, D] (grad)
            t_norm = teacher_norm_all[off:off + n].detach()  # [n, D]
            off += n
            sim_intra = s_norm @ t_norm.t()                        # [n, n] diag = positive, off = siblings
            sim_queue = s_norm @ negatives.t().to(s_norm.dtype)    # [n, Q]
            logits = torch.cat([sim_intra, sim_queue], dim=1) / self.tau  # [n, n+Q]
            target = torch.arange(n, device=logits.device)                # positive is the diagonal
            losses.append(F.cross_entropy(logits, target))

        self._update_student_probe(student_norm_all)
        self._log_xcos(teacher_norm_all)
        return torch.stack(losses).mean()

    def _update_student_probe(self, student_norm_all: torch.Tensor) -> None:
        """Feed the centered+normed student features into the rolling xcos probe."""
        probe = self._student_probe
        s = student_norm_all.detach()
        self._student_probe = s if (probe is None or probe.numel() == 0) else torch.cat([probe, s], dim=0)[-256:]

    @torch.no_grad()
    def _log_xcos(self, teacher_norm_all: torch.Tensor) -> None:
        """Rolling cross-OBJECT cosine of student features (centered residual) -- acceptance metric.
        A healthy per-object branch stays well below the depth branch's collapsed 0.8-0.9."""
        self._diag_step += 1
        probe = self._student_probe
        if probe is None or probe.numel() == 0 or self._diag_step % 50 != 0 or probe.size(0) < 2:
            return
        sim = probe @ probe.t()
        m = ~torch.eye(probe.size(0), dtype=torch.bool, device=probe.device)
        s_xcos = float(sim[m].mean().item())
        t_xcos = float("nan")
        if teacher_norm_all.size(0) > 1:
            tsim = teacher_norm_all @ teacher_norm_all.t()
            tm = ~torch.eye(teacher_norm_all.size(0), dtype=torch.bool, device=teacher_norm_all.device)
            t_xcos = float(tsim[tm].mean().item())
        print(
            f"[{self.diag_name}-diag] step~{self._diag_step} student_xcos={s_xcos:.4f} "
            f"teacher_xcos={t_xcos:.4f} probe_n={probe.size(0)}",
            file=sys.stderr, flush=True,
        )


__all__ = ["DinoAligner"]
