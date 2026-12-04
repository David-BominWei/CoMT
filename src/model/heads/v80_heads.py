"""v80 grounding-reconstruction heads (compose field_decoder primitives into per-channel losses).

  dino  : 4 tokens -> LatentFieldDecoder -> reconstruct the SAM-mask-selected object patches of the
          SHARED image DINOv2 field.
  gdino : 4 tokens -> LatentFieldDecoder -> reconstruct the FULL image DINOv2 field.
  gdepth: 4 tokens, token j <-> DepthAnything level j -> dense response map S_j -> upsample+mean ->
          dense depth D_hat -> L1 (+grad/rank) to teacher depth. Preserves 4 spatial levels (Δ, no collapse).

Every head exposes a `.report(...)` = real/shuffled/foreign/constant token-dependence (Δ4).
All target fields are frozen; only the small decoders/projectors here are trained.
"""
from __future__ import annotations
import torch
import torch.nn as nn
import torch.nn.functional as F
from .field_decoder import LatentFieldDecoder, field_recon_loss, token_dependence_report


class FieldReconHead(nn.Module):
    """Shared head for dino (masked) and gdino (full): 4 token hiddens -> reconstruct DINOv2 field."""
    def __init__(self, hidden_size: int, d_v: int, gh: int, gw: int,
                 d_model: int = 256, n_layers: int = 2, n_heads: int = 4):
        super().__init__()
        self.gh, self.gw = int(gh), int(gw)
        self.decoder = LatentFieldDecoder(int(hidden_size), int(d_v), gh, gw,
                                          d_model=d_model, n_heads=n_heads, n_layers=n_layers)

    def forward(self, Z: torch.Tensor, target: torch.Tensor, mask: torch.Tensor | None = None):
        """Z:[B,K,H]  target:[B,gh*gw,d_v]  mask:[B,gh*gw] or None -> scalar cosine recon loss."""
        return field_recon_loss(self.decoder(Z), target, mask, mode="cosine")

    @torch.no_grad()
    def report(self, Z, target, mask=None):
        return token_dependence_report(self.decoder, Z, target, mask, mode="cosine")


class GdepthLevelRecon(nn.Module):
    """4 gdepth tokens, one per DepthAnything level. Token j -> projector_j -> z_j; dense response
    S_j(x,y) = <z_j, F_dep^{(j)}(x,y)>; resize all S_j to a common HxW, mean -> D_hat; supervise vs
    teacher depth with L1 + gradient-match + sampled ordinal ranking (v63 terms)."""
    def __init__(self, hidden_size: int, level_dims: list[int], out_hw: int = 32,
                 grad_w: float = 0.5, rank_w: float = 0.25, rank_margin: float = 0.1, rank_tau: float = 0.02,
                 tokens_per_level: int = 1):
        super().__init__()
        self.n = len(level_dims); self.out_hw = int(out_hw)
        # tokens_per_level>1 gives each DepthAnything level several gdepth tokens, so its response map is
        # a sum of that many cosine fields instead of a single rank-1 one. With 1 token per level the
        # whole depth map is constrained to the mean of 4 rank-1 fields -- the measured capacity limit.
        self.tpl = max(1, int(tokens_per_level))
        self.proj = nn.ModuleList([nn.Linear(int(hidden_size), int(d))
                                   for d in level_dims for _ in range(self.tpl)])
        # mean-of-cosines lives in [-1,1] and in practice spans far less, while the teacher depth map is
        # min-max normalised to [0,1] -- measured pred std came out 1.5x too small, leaving an
        # irreducible L1 floor that dilutes the gradient carrying the token<->level correspondence.
        # Two GLOBAL parameters (shared across images, so this cannot degenerate into a per-image
        # affine fit that would remove the task) let the response use the full target range.
        self.out_scale = nn.Parameter(torch.ones(1))
        self.out_shift = nn.Parameter(torch.zeros(1))
        self.grad_w, self.rank_w, self.rank_margin, self.rank_tau = grad_w, rank_w, rank_margin, rank_tau

    def dense(self, Z: torch.Tensor, levels: list[torch.Tensor]) -> torch.Tensor:
        """Z:[K>=n*tpl,H]; levels: list of [h_j,w_j,d_j] frozen feats -> D_hat [out_hw,out_hw]."""
        maps = []
        for j in range(self.n):
            S = None
            for t in range(self.tpl):
                k = j * self.tpl + t                                         # token k -> level j
                z = self.proj[k](Z[k].to(self.proj[k].weight.dtype))        # [d_j]
                Fj = levels[j].to(z.dtype)                                   # [h_j,w_j,d_j]
                Sk = torch.einsum("hwd,d->hw", F.normalize(Fj, dim=-1), F.normalize(z, dim=-1))
                S = Sk if S is None else S + Sk
            S = S / self.tpl                                                 # keep the [-1,1] scale
            maps.append(F.interpolate(S[None, None], size=(self.out_hw, self.out_hw),
                                      mode="bilinear", align_corners=False)[0, 0])
        return torch.stack(maps, 0).mean(0) * self.out_scale + self.out_shift   # [out_hw,out_hw]

    def loss(self, Z: torch.Tensor, levels: list[torch.Tensor], depth_target: torch.Tensor) -> torch.Tensor:
        pred = self.dense(Z, levels)
        t = depth_target.to(pred.dtype)
        l = F.smooth_l1_loss(pred, t)
        # gradient match
        pgx = pred[:, 1:] - pred[:, :-1]; pgy = pred[1:, :] - pred[:-1, :]
        tgx = t[:, 1:] - t[:, :-1];       tgy = t[1:, :] - t[:-1, :]
        l = l + self.grad_w * (F.l1_loss(pgx, tgx) + F.l1_loss(pgy, tgy))
        # sampled ordinal ranking (skip ambiguous pairs)
        fp = pred.reshape(-1); ft = t.reshape(-1); n = ft.numel()
        i = torch.randint(0, n, (min(2048, n),), device=pred.device)
        k = torch.randint(0, n, (min(2048, n),), device=pred.device)
        gap = ft[i] - ft[k]; keep = gap.abs() > self.rank_tau
        if keep.any():
            s = torch.sign(gap[keep]); dp = fp[i][keep] - fp[k][keep]
            l = l + self.rank_w * F.relu(self.rank_margin - s * dp).mean()
        return l

    @torch.no_grad()
    def report(self, Z, levels, depth_target):
        real = float(self.loss(Z, levels, depth_target))
        const = float(self.loss(Z.mean(0, keepdim=True).expand_as(Z), levels, depth_target))
        return {"real": real, "constant": const, "gap_real_vs_constant": const - real}


if __name__ == "__main__":
    torch.manual_seed(0)
    H, d_v, gh, gw = 2560, 1024, 37, 37
    # FieldReconHead smoke
    head = FieldReconHead(H, d_v, gh, gw, d_model=256, n_layers=2)
    Z = torch.randn(8, 4, H); tgt = torch.randn(8, gh * gw, d_v); mask = (torch.rand(8, gh * gw) > 0.6).float()
    lo = head(Z, tgt); lg = head(Z, tgt, mask)
    print(f"[FieldReconHead] full_loss={lo.item():.3f} masked_loss={lg.item():.3f} params={sum(p.numel() for p in head.parameters())/1e6:.2f}M")
    assert lo.requires_grad and lg.requires_grad
    # GdepthLevelRecon smoke
    lvl_dims = [256, 512, 1024, 1024]
    gd = GdepthLevelRecon(H, lvl_dims, out_hw=32)
    levels = [torch.randn(hw, hw, d) for hw, d in zip([37, 37, 37, 37], lvl_dims)]
    dl = gd.loss(torch.randn(4, H), levels, torch.rand(32, 32))
    print(f"[GdepthLevelRecon] loss={dl.item():.3f} params={sum(p.numel() for p in gd.parameters())/1e6:.2f}M")
    assert dl.requires_grad
    print("OK: v80 heads forward + backward-ready.")


class GdepthDPTRecon(nn.Module):
    """v83 (CoVT-style): the 4 <gdepth> tokens must reconstruct a REAL depth map through the FROZEN
    DepthAnything DPT decoder.

    Why this replaces GdepthLevelRecon. That head gave each token a single 1024-d vector z_j and
    dotted it with the frozen level field: S_j(x,y) = <z_j, F_j(x,y)>. The spatial structure of the
    resulting "depth map" therefore comes ENTIRELY from the frozen features -- the token only picks a
    direction in feature space, a rank-1 modulation. The offline check said so and was misread at the
    time: replacing all four tokens by their mean moved the loss by 0.0029 out of 0.024, i.e. token
    identity barely mattered, while the 0.971 correlation being celebrated was really measuring how
    much depth the FROZEN features already carry.

    Here each token is expanded into a full patch field via learned positional queries (the same
    cross-attention primitive that works on the dino channel), the four fields are handed to the
    pretrained DPTHead exactly as the real encoder's intermediate layers would be, and the decoded
    depth is supervised against the teacher map. The decoder is frozen, so the only way to lower the
    loss is for the tokens to actually carry the scene's depth.
    """

    def __init__(self, hidden_size: int, dpt_head: nn.Module, level_dims: list[int],
                 gh: int = 37, gw: int = 37, d_model: int = 256, n_layers: int = 2, n_heads: int = 4,
                 grad_w: float = 0.5, rank_w: float = 0.25, rank_margin: float = 0.1,
                 rank_tau: float = 0.02, out_hw: int = 32):
        super().__init__()
        self.gh, self.gw, self.out_hw = int(gh), int(gw), int(out_hw)
        self.n = len(level_dims)
        # one field decoder per level: token j -> [gh*gw, d_j]
        self.expanders = nn.ModuleList([
            LatentFieldDecoder(int(hidden_size), int(d), gh, gw,
                               d_model=d_model, n_heads=n_heads, n_layers=n_layers)
            for d in level_dims])
        # the pretrained depth decoder is a FROZEN teacher, not a trained module: keep it out of
        # this module's parameter list so the optimizer and DDP never see it.
        object.__setattr__(self, "_dpt", dpt_head)
        for p in dpt_head.parameters():
            p.requires_grad_(False)
        self.grad_w, self.rank_w, self.rank_margin, self.rank_tau = grad_w, rank_w, rank_margin, rank_tau

    def decode(self, Z: torch.Tensor) -> torch.Tensor:
        """Z:[K>=n,H] -> depth map [out_hw,out_hw] produced by the frozen DPT decoder."""
        feats = []
        for j in range(self.n):
            f = self.expanders[j](Z[j: j + 1].unsqueeze(0))      # [1, gh*gw, d_j]
            feats.append((f,))                                    # DPTHead reads element[0]
        dtype = next(self._dpt.parameters()).dtype
        feats = [(f[0].to(dtype),) for f in feats]
        # The decoder is hidden from the module tree (object.__setattr__) so the optimizer and DDP
        # never see it -- which also means .to(device) skips it. Move it lazily to wherever the
        # tokens live, once.
        _w = next(self._dpt.parameters())
        if _w.device != Z.device:
            self._dpt.to(Z.device)
            dtype = next(self._dpt.parameters()).dtype
            feats = [(f[0].to(dtype), ) for f in feats]
        depth = self._dpt(feats, self.gh, self.gw)                # [1,1,gh*14,gw*14]
        depth = F.interpolate(depth.float(), size=(self.out_hw, self.out_hw),
                              mode="bilinear", align_corners=False)[0, 0]
        # DepthAnything emits unnormalised relative depth; the teacher map is per-image min-max
        # scaled to [0,1], so match that convention instead of learning an arbitrary offset.
        lo, hi = depth.min(), depth.max()
        return (depth - lo) / (hi - lo + 1e-6)

    def loss(self, Z: torch.Tensor, depth_target: torch.Tensor) -> torch.Tensor:
        pred = self.decode(Z)
        t = depth_target.to(pred.dtype)
        l = F.smooth_l1_loss(pred, t)
        pgx = pred[:, 1:] - pred[:, :-1]; pgy = pred[1:, :] - pred[:-1, :]
        tgx = t[:, 1:] - t[:, :-1];       tgy = t[1:, :] - t[:-1, :]
        l = l + self.grad_w * (F.l1_loss(pgx, tgx) + F.l1_loss(pgy, tgy))
        fp, ft = pred.reshape(-1), t.reshape(-1); n = ft.numel()
        i = torch.randint(0, n, (min(2048, n),), device=pred.device)
        k = torch.randint(0, n, (min(2048, n),), device=pred.device)
        gap = ft[i] - ft[k]; keep = gap.abs() > self.rank_tau
        if keep.any():
            s = torch.sign(gap[keep]); dp = fp[i][keep] - fp[k][keep]
            l = l + self.rank_w * F.relu(self.rank_margin - s * dp).mean()
        return l

    @torch.no_grad()
    def report(self, Z: torch.Tensor, depth_target: torch.Tensor):
        real = float(self.loss(Z, depth_target))
        const = float(self.loss(Z.mean(0, keepdim=True).expand_as(Z), depth_target))
        shuf = float(self.loss(Z[torch.randperm(Z.size(0))], depth_target))
        return {"real": real, "constant": const, "shuffled": shuf,
                "gap_vs_constant": const - real, "gap_vs_shuffled": shuf - real}
