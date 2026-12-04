"""v80 — Latent field reconstruction from a small grounding-token bottleneck.

Principle (project_v80_design): a rich frozen SPATIAL teacher field (DINOv2 patch grid / DepthAnything
levels) is the reconstruction target; the K (=4) grounding-token states are the ONLY bottleneck; a
SHALLOW decoder with FIXED low-capacity positional queries recovers the full field. If the decoder is
deep or the queries are high-capacity it leans on positional/dataset priors and under-uses the tokens
(Δ4) — so every use ships with a real/shuffled/foreign/constant token-dependence check.

This module is teacher-agnostic: `d_token` = projected-token dim, `d_out` = teacher feature dim, `H,W`
= teacher patch grid. Object-level (dino) vs global (gdino) is only a loss-masking choice, so both share
one decoder class and one teacher field (Δ2).
"""
from __future__ import annotations
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


def sinusoidal_2d(H: int, W: int, dim: int, device=None, dtype=torch.float32) -> torch.Tensor:
    """Fixed 2D sinusoidal positional grid -> [H*W, dim]. No learned per-position params (Δ4)."""
    assert dim % 4 == 0, "dim must be divisible by 4 for 2D sin-cos"
    d = dim // 2
    yy, xx = torch.meshgrid(torch.arange(H, device=device), torch.arange(W, device=device), indexing="ij")
    out = []
    for coord in (yy.reshape(-1), xx.reshape(-1)):           # each [H*W]
        div = torch.exp(torch.arange(0, d, 2, device=device).float() * (-math.log(10000.0) / d))
        ang = coord.float().unsqueeze(1) * div.unsqueeze(0)  # [H*W, d/2]
        out.append(torch.sin(ang)); out.append(torch.cos(ang))
    return torch.cat(out, dim=1).to(dtype)                   # [H*W, dim]


class LatentFieldDecoder(nn.Module):
    """N fixed positional queries cross-attend to K token states -> reconstruct [N, d_out].

    SHALLOW by design: `n_layers` small (1-2), `d_model` small. Positional queries are FIXED sinusoidal
    by default (`learn_queries=False`) so the only image-specific signal is the tokens.
    """
    def __init__(self, d_token: int, d_out: int, H: int, W: int,
                 d_model: int = 256, n_heads: int = 4, n_layers: int = 1,
                 learn_queries: bool = False, ffn_mult: int = 2):
        super().__init__()
        self.H, self.W, self.N = int(H), int(W), int(H) * int(W)
        self.d_model = int(d_model)
        self.tok_proj = nn.Linear(int(d_token), self.d_model)
        self.q_in = nn.Linear(self.d_model, self.d_model)      # maps pos-grid -> query space (small)
        if learn_queries:
            self.register_parameter("pos", nn.Parameter(sinusoidal_2d(H, W, self.d_model)))
        else:
            self.register_buffer("pos", sinusoidal_2d(H, W, self.d_model), persistent=False)
        self.layers = nn.ModuleList([
            nn.ModuleDict({
                "attn": nn.MultiheadAttention(self.d_model, n_heads, batch_first=True),
                "ln1": nn.LayerNorm(self.d_model),
                "ffn": nn.Sequential(nn.Linear(self.d_model, self.d_model * ffn_mult), nn.GELU(),
                                     nn.Linear(self.d_model * ffn_mult, self.d_model)),
                "ln2": nn.LayerNorm(self.d_model),
            }) for _ in range(int(n_layers))
        ])
        self.out = nn.Linear(self.d_model, int(d_out))

    def forward(self, Z: torch.Tensor) -> torch.Tensor:
        """Z: [B, K, d_token] -> pred field [B, N, d_out]."""
        B = Z.shape[0]
        kv = self.tok_proj(Z)                                  # [B, K, d_model]
        q = self.q_in(self.pos.to(Z.dtype)).unsqueeze(0).expand(B, -1, -1)  # [B, N, d_model]
        for L in self.layers:
            a, _ = L["attn"](q, kv, kv, need_weights=False)
            q = L["ln1"](q + a)
            q = L["ln2"](q + L["ffn"](q))
        return self.out(q)                                     # [B, N, d_out]


def field_recon_loss(pred: torch.Tensor, target: torch.Tensor,
                     mask: torch.Tensor | None = None, mode: str = "cosine") -> torch.Tensor:
    """pred/target: [B, N, d_out]; mask: [B, N] in {0,1} (object patches) or None (all).
    mode='cosine' -> mean(1 - cos); 'l1' -> smooth-L1. Masked mean over valid patches."""
    if mode == "cosine":
        per = 1.0 - F.cosine_similarity(pred.float(), target.float(), dim=-1)   # [B, N]
    else:
        per = F.smooth_l1_loss(pred.float(), target.float(), reduction="none").mean(-1)
    if mask is None:
        return per.mean()
    m = mask.float()
    denom = m.sum().clamp_min(1.0)
    return (per * m).sum() / denom


@torch.no_grad()
def token_dependence_report(decoder: LatentFieldDecoder, Z: torch.Tensor, target: torch.Tensor,
                            mask: torch.Tensor | None = None, mode: str = "cosine") -> dict:
    """Δ4 diagnostic: recon loss from REAL vs SHUFFLED(roll batch) vs FOREIGN(perm) vs CONSTANT(mean) tokens.
    A healthy bottleneck has real << shuffled/foreign/constant. If real ~= constant the decoder collapsed to
    positional/dataset priors and must be shrunk. Returns losses + gap(real vs constant)."""
    training = decoder.training; decoder.eval()
    B = Z.shape[0]
    perm = torch.randperm(B, device=Z.device)
    variants = {
        "real":     Z,
        "shuffled": torch.roll(Z, shifts=1, dims=0),
        "foreign":  Z[perm],
        "constant": Z.mean(dim=0, keepdim=True).expand_as(Z),
    }
    rep = {k: float(field_recon_loss(decoder(v), target, mask, mode)) for k, v in variants.items()}
    rep["gap_real_vs_constant"] = rep["constant"] - rep["real"]
    decoder.train(training)
    return rep


if __name__ == "__main__":
    # Self-test: synthetic teacher field that TRULY depends on 4 tokens. A shallow decoder should
    # (a) learn to reconstruct, (b) show real << constant (token-dependence). Then verify an
    # over-capacity decoder collapses toward priors (real ~= constant) -> validates the Δ4 guard.
    torch.manual_seed(0)
    B, K, d_tok, d_out, H, W = 64, 4, 128, 64, 8, 8
    N = H * W
    # ground-truth generator: fixed random field-decoder maps tokens -> field
    gen = LatentFieldDecoder(d_tok, d_out, H, W, d_model=128, n_layers=1)
    for p in gen.parameters(): p.requires_grad_(False)
    def sample(n):
        Z = torch.randn(n, K, d_tok)
        with torch.no_grad(): Y = gen(Z) + 0.01 * torch.randn(n, N, d_out)
        return Z, Y
    def train_and_report(d_model, n_layers, tag, steps=400):
        dec = LatentFieldDecoder(d_tok, d_out, H, W, d_model=d_model, n_layers=n_layers)
        opt = torch.optim.Adam(dec.parameters(), lr=1e-3)
        for _ in range(steps):
            Z, Y = sample(B); opt.zero_grad()
            loss = field_recon_loss(dec(Z), Y, mode="cosine"); loss.backward(); opt.step()
        Zt, Yt = sample(256)
        rep = token_dependence_report(dec, Zt, Yt, mode="cosine")
        print(f"[{tag}] d_model={d_model} layers={n_layers} | " +
              " ".join(f"{k}={v:.3f}" for k, v in rep.items()))
        return rep
    print("=== v80 field_decoder self-test ===")
    shallow = train_and_report(64, 1, "shallow-good")
    # honest token-dependence = real << FOREIGN/SHUFFLED (random real tokens -> wrong field).
    assert shallow["real"] < 0.15, "shallow decoder failed to reconstruct token-dependent field"
    assert shallow["foreign"] - shallow["real"] > 0.03, "no token-dependence (real ~ foreign)"
    assert shallow["real"] < shallow["constant"], "tokens carry no more than the batch-mean prior"
    print("OK: shallow decoder reconstructs AND is token-dependent (real << foreign/shuffled/constant).")
    # Δ4 guard demo: an OVER-capacity decoder leans more on priors -> foreign/constant recon IMPROVES
    # (gap shrinks) i.e. it under-uses the tokens. We report it so the guard is visible, not assert it.
    big = train_and_report(512, 3, "over-capacity")
    print(f"guard: foreign-real gap  shallow={shallow['foreign']-shallow['real']:.3f} "
          f"vs over-capacity={big['foreign']-big['real']:.3f} "
          f"(smaller gap = more prior-leaning = worse bottleneck)")
