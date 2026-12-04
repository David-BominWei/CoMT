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

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn


def _zero_scalar(reference: torch.Tensor) -> torch.Tensor:
    return reference.sum() * 0.0


def _zero_stats(reference: torch.Tensor) -> dict[str, torch.Tensor]:
    zero = _zero_scalar(reference)
    return {
        "codebook_perplexity": zero.clone(),
        "usage_fraction": zero.clone(),
        "dead_code_fraction": zero.clone(),
    }


@dataclass
class QuantizerOutput:
    latents: torch.Tensor
    quantizer_loss: torch.Tensor
    stats: dict[str, torch.Tensor]
    encoding_indices: torch.Tensor | None = None  # [N] for VQ, [N, n_splits] for SplitVQ


class IdentityQuantizer(nn.Module):
    def forward(self, latents: torch.Tensor) -> QuantizerOutput:
        return QuantizerOutput(
            latents=latents,
            quantizer_loss=_zero_scalar(latents),
            stats=_zero_stats(latents),
        )


class SoftLatentAdapter(nn.Module):
    def __init__(
        self,
        *,
        input_dim: int,
        bottleneck_dim: int | None = None,
        use_residual: bool = True,
    ) -> None:
        super().__init__()
        self.input_dim = int(input_dim)
        self.bottleneck_dim = int(bottleneck_dim or input_dim)
        self.use_residual = bool(use_residual)

        self.down_proj = nn.Linear(self.input_dim, self.bottleneck_dim)
        self.up_proj = nn.Linear(self.bottleneck_dim, self.input_dim)
        self.activation = nn.SiLU()

    def forward(self, latents: torch.Tensor) -> QuantizerOutput:
        # Run the adapter in the proj weights' dtype. Under LoRA the quantizer weights are
        # fp32, so this is identical to the previous latents.float(); under full-FT + DeepSpeed
        # bf16 the weights are bf16, so matching avoids "mat1 and mat2 must have the same dtype".
        inputs = latents.to(self.down_proj.weight.dtype)
        adapted = self.up_proj(self.activation(self.down_proj(inputs)))
        if self.use_residual:
            adapted = inputs + adapted

        return QuantizerOutput(
            latents=adapted.to(dtype=latents.dtype),
            quantizer_loss=_zero_scalar(latents),
            stats=_zero_stats(latents),
        )


class VectorQuantizer(nn.Module):
    def __init__(
        self,
        *,
        input_dim: int,
        bottleneck_dim: int | None = None,
        codebook_size: int = 128,
        commitment_weight: float = 0.25,
        codebook_weight: float = 1.0,
        entropy_weight: float = 0.0,
        warmup_forward_calls: int = 0,
        use_residual: bool = True,
        use_input_norm: bool = False,
        revival_threshold: float = 0.0,
    ) -> None:
        super().__init__()
        self.input_dim = int(input_dim)
        self.bottleneck_dim = int(bottleneck_dim or input_dim)
        self.codebook_size = int(codebook_size)
        self.commitment_weight = float(commitment_weight)
        self.codebook_weight = float(codebook_weight)
        self.entropy_weight = float(entropy_weight)
        self.warmup_forward_calls = int(warmup_forward_calls)
        self.use_residual = bool(use_residual)
        self.revival_threshold = float(revival_threshold)
        self.register_buffer("_forward_count", torch.zeros(1, dtype=torch.long), persistent=True)

        if self.codebook_size < 1:
            raise ValueError("`codebook_size` must be >= 1.")

        # LayerNorm before pre_proj removes the constant-base component of encoder
        # outputs that causes codebook collapse (all inputs cluster near one direction).
        self.input_norm = nn.LayerNorm(self.input_dim) if use_input_norm else nn.Identity()

        self.pre_proj = (
            nn.Identity() if self.bottleneck_dim == self.input_dim
            else nn.Linear(self.input_dim, self.bottleneck_dim)
        )
        # post_proj only used in residual mode to expand back to input_dim
        if self.use_residual:
            self.post_proj = (
                nn.Identity() if self.bottleneck_dim == self.input_dim
                else nn.Linear(self.bottleneck_dim, self.input_dim)
            )

        self.codebook = nn.Embedding(self.codebook_size, self.bottleneck_dim)
        nn.init.normal_(self.codebook.weight, mean=0.0, std=0.02)

        if self.revival_threshold > 0.0:
            # EMA of per-code usage probability; initialised to uniform.
            self.register_buffer(
                "_ema_usage",
                torch.ones(self.codebook_size) / self.codebook_size,
                persistent=False,
            )

    def forward(self, latents: torch.Tensor) -> QuantizerOutput:
        if self.training:
            self._forward_count.add_(1)
        if self.warmup_forward_calls > 0 and int(self._forward_count.item()) <= self.warmup_forward_calls:
            zero = _zero_scalar(latents)
            # In non-residual mode the downstream projector expects bottleneck_dim, not input_dim.
            # During warmup pass-through, project down so shapes stay consistent.
            warmup_out = self.pre_proj(latents.float()).to(dtype=latents.dtype) if not self.use_residual else latents
            return QuantizerOutput(
                latents=warmup_out,
                quantizer_loss=zero,
                stats=_zero_stats(latents),
                encoding_indices=None,
            )
        inputs = latents.float()
        # LayerNorm removes the constant-base direction so all codes compete fairly.
        # Original inputs kept for the residual path (skip connection adds back to raw).
        normed_inputs = self.input_norm(inputs)
        projected = self.pre_proj(normed_inputs)
        # L2-normalize so distances and losses are scale-invariant (bounded in [0, 2]).
        # Without this, drifting encoder scale causes commitment loss to explode.
        projected_n = F.normalize(projected, p=2, dim=-1)
        codebook_n = F.normalize(self.codebook.weight, p=2, dim=-1)
        flat_projected_n = projected_n.reshape(-1, self.bottleneck_dim)

        distances = (
            flat_projected_n.pow(2).sum(dim=1, keepdim=True)
            - 2.0 * flat_projected_n @ codebook_n.t()
            + codebook_n.pow(2).sum(dim=1).unsqueeze(0)
        )
        encoding_indices = torch.argmin(distances, dim=1)
        quantized_n = codebook_n[encoding_indices].view_as(projected_n)
        quantized_st = projected_n + (quantized_n - projected_n).detach()

        commitment_loss = F.mse_loss(projected_n, quantized_n.detach())
        codebook_loss = F.mse_loss(quantized_n, projected_n.detach())

        code_counts = torch.bincount(encoding_indices, minlength=self.codebook_size).float()
        usage_probs = code_counts / code_counts.sum().clamp_min(1.0)
        entropy = -(usage_probs * usage_probs.clamp_min(1e-12).log()).sum()
        perplexity = entropy.exp()
        usage_fraction = usage_probs.gt(0).float().mean()
        dead_code_fraction = 1.0 - usage_fraction

        quantizer_loss = self.codebook_weight * codebook_loss + self.commitment_weight * commitment_loss
        if self.entropy_weight > 0.0:
            quantizer_loss = quantizer_loss - self.entropy_weight * entropy

        # Dead-code revival: reset codes whose EMA usage drops below threshold to
        # random encoder outputs from the current batch, forcing them back into play.
        if self.training and self.revival_threshold > 0.0:
            with torch.no_grad():
                self._ema_usage.mul_(0.99).add_(0.01 * usage_probs)
                dead_mask = self._ema_usage < (self.revival_threshold / self.codebook_size)
                n_dead = int(dead_mask.sum().item())
                if n_dead > 0 and flat_projected_n.shape[0] >= n_dead:
                    perm = torch.randperm(flat_projected_n.shape[0], device=flat_projected_n.device)[:n_dead]
                    self.codebook.weight.data[dead_mask] = flat_projected_n[perm]
                    self._ema_usage[dead_mask] = 1.0 / self.codebook_size

        if self.use_residual:
            # Residual: VQ adds a structured discrete delta on top of the raw input.
            dequantized = inputs + self.post_proj(quantized_st)
        else:
            # Pure encode-decode: output stays in bottleneck_dim space.
            # Downstream sam_projector must be built with bottleneck_dim as its input_dim.
            dequantized = quantized_st
        stats = {
            "codebook_perplexity": perplexity,
            "usage_fraction": usage_fraction,
            "dead_code_fraction": dead_code_fraction,
        }
        return QuantizerOutput(
            latents=dequantized.to(dtype=latents.dtype),
            quantizer_loss=quantizer_loss,
            stats=stats,
            encoding_indices=encoding_indices.view(latents.shape[:-1]),
        )


class SplitVectorQuantizer(nn.Module):
    """Product / split VQ: divides the bottleneck into n_splits independent sub-vectors,
    each quantized by its own codebook.  Output shape equals bottleneck_dim (concat of
    per-split quantized vectors).  encoding_indices has shape [N, n_splits].
    Always operates as a non-residual bottleneck — the downstream projector must accept
    bottleneck_dim as its input_dim."""

    def __init__(
        self,
        *,
        input_dim: int,
        bottleneck_dim: int,
        codebook_size: int = 128,
        n_splits: int = 4,
        commitment_weight: float = 0.25,
        codebook_weight: float = 1.0,
        entropy_weight: float = 0.0,
        warmup_forward_calls: int = 0,
    ) -> None:
        super().__init__()
        if int(bottleneck_dim) % int(n_splits) != 0:
            raise ValueError(
                f"bottleneck_dim ({bottleneck_dim}) must be divisible by n_splits ({n_splits})."
            )
        self.input_dim = int(input_dim)
        self.bottleneck_dim = int(bottleneck_dim)
        self.n_splits = int(n_splits)
        self.sub_dim = self.bottleneck_dim // self.n_splits
        self.codebook_size = int(codebook_size)
        self.commitment_weight = float(commitment_weight)
        self.codebook_weight = float(codebook_weight)
        self.entropy_weight = float(entropy_weight)
        self.warmup_forward_calls = int(warmup_forward_calls)
        self.register_buffer("_forward_count", torch.zeros(1, dtype=torch.long), persistent=True)

        self.pre_proj = (
            nn.Identity() if self.bottleneck_dim == self.input_dim
            else nn.Linear(self.input_dim, self.bottleneck_dim)
        )
        self.codebooks = nn.ModuleList([
            nn.Embedding(self.codebook_size, self.sub_dim) for _ in range(self.n_splits)
        ])
        for cb in self.codebooks:
            nn.init.normal_(cb.weight, mean=0.0, std=0.02)

    def forward(self, latents: torch.Tensor) -> QuantizerOutput:
        if self.training:
            self._forward_count.add_(1)
        in_warmup = (
            self.warmup_forward_calls > 0
            and int(self._forward_count.item()) <= self.warmup_forward_calls
        )

        projected = self.pre_proj(latents.float())  # [N, bottleneck_dim]

        if in_warmup:
            return QuantizerOutput(
                latents=projected.to(dtype=latents.dtype),
                quantizer_loss=_zero_scalar(latents),
                stats=_zero_stats(latents),
                encoding_indices=None,
            )

        splits = projected.split(self.sub_dim, dim=-1)  # n_splits × [N, sub_dim]

        all_quantized: list[torch.Tensor] = []
        all_indices: list[torch.Tensor] = []
        total_commit_loss = _zero_scalar(latents)
        total_cb_loss = _zero_scalar(latents)
        total_entropy = _zero_scalar(latents)
        perplexity_sum = _zero_scalar(latents)
        usage_sum = _zero_scalar(latents)

        for sub_vec, codebook in zip(splits, self.codebooks):
            sub_n = F.normalize(sub_vec, p=2, dim=-1)
            cb_n = F.normalize(codebook.weight, p=2, dim=-1)

            distances = (
                sub_n.pow(2).sum(dim=1, keepdim=True)
                - 2.0 * sub_n @ cb_n.t()
                + cb_n.pow(2).sum(dim=1).unsqueeze(0)
            )
            indices = torch.argmin(distances, dim=1)
            quantized_n = cb_n[indices]
            quantized_st = sub_n + (quantized_n - sub_n).detach()

            total_commit_loss = total_commit_loss + F.mse_loss(sub_n, quantized_n.detach())
            total_cb_loss = total_cb_loss + F.mse_loss(quantized_n, sub_n.detach())

            code_counts = torch.bincount(indices, minlength=self.codebook_size).float()
            usage_probs = code_counts / code_counts.sum().clamp_min(1.0)
            entropy = -(usage_probs * usage_probs.clamp_min(1e-12).log()).sum()
            total_entropy = total_entropy + entropy
            perplexity_sum = perplexity_sum + entropy.exp()
            usage_sum = usage_sum + usage_probs.gt(0).float().mean()

            all_quantized.append(quantized_st)
            all_indices.append(indices)

        output = torch.cat(all_quantized, dim=-1)  # [N, bottleneck_dim]
        encoding_indices = torch.stack(all_indices, dim=-1)  # [N, n_splits]

        quantizer_loss = self.codebook_weight * total_cb_loss + self.commitment_weight * total_commit_loss
        if self.entropy_weight > 0.0:
            quantizer_loss = quantizer_loss - self.entropy_weight * total_entropy

        n = float(self.n_splits)
        avg_usage = usage_sum / n
        stats = {
            "codebook_perplexity": perplexity_sum / n,
            "usage_fraction": avg_usage,
            "dead_code_fraction": 1.0 - avg_usage,
        }
        return QuantizerOutput(
            latents=output.to(dtype=latents.dtype),
            quantizer_loss=quantizer_loss,
            stats=stats,
            encoding_indices=encoding_indices,
        )


def build_quantizer(
    *,
    mode: str,
    input_dim: int,
    bottleneck_dim: int | None = None,
    codebook_size: int = 128,
    commitment_weight: float = 0.25,
    codebook_weight: float = 1.0,
    entropy_weight: float = 0.0,
    warmup_forward_calls: int = 0,
    use_residual: bool = True,
    use_input_norm: bool = False,
    revival_threshold: float = 0.0,
    n_splits: int = 1,
) -> nn.Module:
    normalized_mode = str(mode).strip().lower()
    if normalized_mode in {"", "none", "identity"}:
        return IdentityQuantizer()
    if normalized_mode == "soft":
        return SoftLatentAdapter(
            input_dim=input_dim,
            bottleneck_dim=bottleneck_dim,
        )
    if normalized_mode == "vq":
        if int(n_splits) > 1:
            if bottleneck_dim is None:
                raise ValueError("`bottleneck_dim` is required for SplitVectorQuantizer (n_splits > 1).")
            return SplitVectorQuantizer(
                input_dim=input_dim,
                bottleneck_dim=int(bottleneck_dim),
                codebook_size=codebook_size,
                n_splits=int(n_splits),
                commitment_weight=commitment_weight,
                codebook_weight=codebook_weight,
                entropy_weight=entropy_weight,
                warmup_forward_calls=warmup_forward_calls,
            )
        return VectorQuantizer(
            input_dim=input_dim,
            bottleneck_dim=bottleneck_dim,
            codebook_size=codebook_size,
            commitment_weight=commitment_weight,
            codebook_weight=codebook_weight,
            entropy_weight=entropy_weight,
            warmup_forward_calls=warmup_forward_calls,
            use_residual=use_residual,
            use_input_norm=use_input_norm,
            revival_threshold=revival_threshold,
        )

    raise ValueError(f"Unsupported quantizer mode: {mode!r}. Expected one of: none, soft, vq.")


__all__ = [
    "IdentityQuantizer",
    "QuantizerOutput",
    "SoftLatentAdapter",
    "SplitVectorQuantizer",
    "VectorQuantizer",
    "build_quantizer",
]
