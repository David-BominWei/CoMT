"""v64 da_hybrid: DepthAnything-native gdepth objective.

Primary  : per-LEVEL, cross-IMAGE InfoNCE between the 4 <|gdepth_pad|> hiddens (projected) and the
           4 mean-pooled DepthAnything intermediate-level features. Same-level negatives only, drawn
           from other images via distributed all_gather + FOUR level-specific queues (Q0..Q3). No
           mixing of targets across levels.
Auxiliary: CoVT-style dense reconstruction — each token scores the frozen DA patch field of its level
           -> per-level depth map -> mean -> L1 vs the frozen DA depth output. Aux only; weight lambda.

Kept deliberately separate from DinoAligner (whose negatives are within-image siblings, the WRONG
pairing here). The v62 InfoNCE path is untouched.
"""
from __future__ import annotations
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    import torch.distributed as dist
except Exception:  # pragma: no cover
    dist = None


def _all_gather_detached(x: torch.Tensor) -> torch.Tensor:
    """All-gather [B,D] across ranks (detached — used only as negatives/positives targets). No grad."""
    if dist is not None and dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1:
        world = dist.get_world_size()
        xs = [torch.zeros_like(x) for _ in range(world)]
        dist.all_gather(xs, x.contiguous())
        xs[dist.get_rank()] = x  # keep local rows exact (still detached below)
        return torch.cat(xs, dim=0).detach()
    return x.detach()


class LevelwiseDAAligner(nn.Module):
    """Per-level cross-image InfoNCE with 4 level-specific queues + all_gather negatives."""

    def __init__(self, feature_dim: int = 1024, n_levels: int = 4, tau: float = 0.07,
                 queue_size: int = 4096, exclude_same_image: bool = True):
        super().__init__()
        self.D = int(feature_dim)
        self.L = int(n_levels)
        self.tau = float(tau)
        self.qs = int(queue_size)
        self.exclude_same_image = bool(exclude_same_image)
        # plain attrs (NOT buffers): per-rank FIFO queues, no DDP sync (mirrors DinoAligner)
        self._queues: list[torch.Tensor | None] = [None] * self.L
        self._qids: list[torch.Tensor | None] = [None] * self.L   # image id per queue slot (false-neg masking)
        self._ptrs: list[int] = [0] * self.L
        self._filled: list[int] = [0] * self.L
        self.last_neg_counts: list[int] = [0] * self.L
        self.last_false_neg: list[int] = [0] * self.L

    def reset_queues(self):
        """Clear all level queues — use before a HELD-OUT evaluation so eval isn't polluted by train items."""
        self._queues = [None] * self.L; self._qids = [None] * self.L
        self._ptrs = [0] * self.L; self._filled = [0] * self.L

    def _queue(self, i: int, ref: torch.Tensor) -> torch.Tensor:
        if self._queues[i] is None:
            q = torch.randn(self.qs, self.D, device=ref.device, dtype=ref.dtype)
            self._queues[i] = q / q.norm(dim=-1, keepdim=True).clamp_min(1e-6)
            self._ptrs[i] = 0
            self._filled[i] = 0
        return self._queues[i]

    def _enqueue(self, i: int, t_norm: torch.Tensor, ids: torch.Tensor) -> None:
        q = self._queue(i, t_norm)
        if self._qids[i] is None:
            self._qids[i] = torch.full((self.qs,), -1, device=t_norm.device, dtype=torch.long)
        qid = self._qids[i]
        n = int(t_norm.size(0))
        if n == 0:
            return
        if n >= self.qs:
            q.copy_(t_norm[-self.qs:]); qid.copy_(ids[-self.qs:]); self._ptrs[i] = 0; self._filled[i] = self.qs; return
        ptr = self._ptrs[i]; end = ptr + n
        if end <= self.qs:
            q[ptr:end] = t_norm; qid[ptr:end] = ids
        else:
            first = self.qs - ptr
            q[ptr:] = t_norm[:first]; qid[ptr:] = ids[:first]
            q[: end - self.qs] = t_norm[first:]; qid[: end - self.qs] = ids[first:]
        self._ptrs[i] = end % self.qs
        self._filled[i] = min(self.qs, self._filled[i] + n)

    def forward(self, pred: torch.Tensor, target: torch.Tensor, img_ids: torch.Tensor = None,
                valid: torch.Tensor = None, use_queue: bool = True, enqueue: bool = True):
        """pred/target: [B,L,D]. pred carries grad; target detached. img_ids [B] = STABLE per-image id
        (so the queue/gather can mask other occurrences of the SAME image as false negatives). valid [B]
        bool marks REAL rows vs DDP PADDING dummies: padding rows still traverse the all_gather (so the
        collective shape matches across ranks) but contribute ZERO loss, are never enqueued, and are masked
        out of every other row's negatives. Returns (loss, info). Set use_queue=False + enqueue=False for a
        clean held-out eval."""
        pred = F.normalize(pred.float(), dim=-1)
        target = F.normalize(target.float(), dim=-1).detach()
        B = pred.size(0)
        if img_ids is None:
            img_ids = torch.arange(B, device=pred.device, dtype=torch.long)
        if valid is None:
            valid = torch.ones(B, device=pred.device, dtype=torch.bool)
        vf = valid.float()
        ddp = dist is not None and dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1
        losses, neg_counts, fn_counts = [], [], []
        for i in range(self.L):
            p = pred[:, i]; t = target[:, i]
            t_all = _all_gather_detached(t)                              # [G,D]  (collective — all ranks)
            if ddp:
                ids_all = _all_gather_detached(img_ids.float()).long()
                valid_all = _all_gather_detached(valid.float()) > 0.5
                pos = torch.arange(B, device=p.device) + dist.get_rank() * B
            else:
                ids_all = img_ids; valid_all = valid
                pos = torch.arange(B, device=p.device)
            cand = t_all; cand_ids = ids_all; cand_valid = valid_all
            if use_queue and self._filled[i] > 0:
                nq = min(self._filled[i], self.qs)
                cand = torch.cat([t_all, self._queue(i, t)[:nq].clone()], 0)
                cand_ids = torch.cat([ids_all, self._qids[i][:nq].clone()], 0)
                cand_valid = torch.cat([cand_valid, torch.ones(nq, device=p.device, dtype=torch.bool)], 0)
            logits = (p @ cand.t()) / self.tau                          # [B, C]
            # block same-image false negatives + INVALID (padding) candidates; keep each row's own positive
            same = cand_ids.unsqueeze(0) == img_ids.unsqueeze(1)         # [B,C]
            block = same | (~cand_valid).unsqueeze(0)
            block[torch.arange(B, device=p.device), pos] = False         # never mask the positive itself
            false_neg = int((same & valid.unsqueeze(1)).sum().item())
            logits = logits.masked_fill(block, float("-inf"))
            ce = F.cross_entropy(logits, pos, reduction="none")          # [B]
            losses.append((ce * vf).sum() / vf.sum().clamp_min(1.0))     # only REAL rows count
            neg_counts.append(int(cand_valid.sum().item() - 1 - false_neg))
            fn_counts.append(false_neg)
            if enqueue and bool(valid.any()):
                self._enqueue(i, t[valid].detach(), img_ids[valid].detach())
        self.last_neg_counts = neg_counts; self.last_false_neg = fn_counts
        return torch.stack(losses).mean(), {"neg_per_level": neg_counts, "false_neg_per_level": fn_counts, "valid": int(vf.sum().item())}


class GdepthDAReconstructor(nn.Module):
    """token_i · stopgrad(F_i)^T -> [B,1,Hf,Wf] -> upsample -> mean over 4 levels -> depth_pred.
    depth_token_generator = shared MLP applied per token, hidden -> da_dim."""

    def __init__(self, hidden: int, da_dim: int = 1024, mlp_hidden: int = 1024):
        super().__init__()
        self.gen = nn.Sequential(nn.Linear(hidden, mlp_hidden), nn.GELU(), nn.Linear(mlp_hidden, da_dim))

    def forward(self, gdepth_h: torch.Tensor, da_feats: list[torch.Tensor],
                patch_hw: tuple[int, int], out_size: tuple[int, int]) -> torch.Tensor:
        # gdepth_h [B,4,hidden]; da_feats: list of 4 [B,N,da_dim]; returns depth_pred [B,1,H,W]
        tokens = self.gen(gdepth_h.to(self.gen[0].weight.dtype))          # [B,4,da_dim]
        Hf, Wf = patch_hw
        maps = []
        for i in range(min(4, len(da_feats))):
            Fi = da_feats[i].detach().to(tokens.dtype)                    # stopgrad the DA features
            score = tokens[:, i:i + 1] @ Fi.transpose(1, 2)               # [B,1,N]
            depth_i = score.reshape(score.size(0), 1, Hf, Wf)
            depth_i = F.interpolate(depth_i, size=out_size, mode="bilinear", align_corners=True)
            maps.append(depth_i)
        return torch.stack(maps, dim=1).mean(dim=1)                       # [B,1,H,W]
