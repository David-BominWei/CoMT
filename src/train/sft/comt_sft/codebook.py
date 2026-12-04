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

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Sequence

import torch


@dataclass
class CodebookAssignmentSummary:
    codebook_perplexity: float
    usage_fraction: float
    dead_code_fraction: float
    mean_squared_distance: float
    max_squared_distance: float
    num_points: int

    def to_dict(self) -> dict[str, float | int]:
        return asdict(self)


@dataclass
class OfflineCodebook:
    codes: torch.Tensor
    summary: CodebookAssignmentSummary
    num_iters: int
    seed: int

    def to_payload(self) -> dict[str, object]:
        return {
            "codes": self.codes.cpu(),
            "summary": self.summary.to_dict(),
            "num_iters": int(self.num_iters),
            "seed": int(self.seed),
        }


def get_visual_code_token_width(codebook_size: int) -> int:
    if codebook_size < 1:
        raise ValueError("`codebook_size` must be >= 1.")
    return max(3, len(str(int(codebook_size) - 1)))


def format_visual_code_token(
    code_id: int,
    *,
    codebook_size: int,
    prefix: str = "vcode",
) -> str:
    prefix = str(prefix).strip().lower()
    if prefix == "":
        raise ValueError("`prefix` must be non-empty.")
    if code_id < 0 or code_id >= int(codebook_size):
        raise ValueError(f"`code_id` must be in [0, {int(codebook_size) - 1}], got {code_id}.")
    width = get_visual_code_token_width(int(codebook_size))
    return f"<|{prefix}_{int(code_id):0{width}d}|>"


def build_visual_code_tokens(
    codebook_size: int,
    *,
    prefix: str = "vcode",
) -> list[str]:
    return [
        format_visual_code_token(code_idx, codebook_size=int(codebook_size), prefix=prefix)
        for code_idx in range(int(codebook_size))
    ]


def _ensure_2d_latents(latents: torch.Tensor, *, label: str) -> torch.Tensor:
    if not torch.is_tensor(latents):
        latents = torch.as_tensor(latents)
    if latents.ndim != 2:
        raise ValueError(f"Expected `{label}` with shape [N, D], got {tuple(latents.shape)}.")
    return latents.detach().to(dtype=torch.float32, device="cpu").contiguous()


def stack_latent_samples(
    latents: torch.Tensor | Sequence[torch.Tensor],
    *,
    max_samples: int | None = None,
    seed: int = 0,
) -> torch.Tensor:
    if torch.is_tensor(latents):
        flat = _ensure_2d_latents(latents, label="latents")
    else:
        chunks: list[torch.Tensor] = []
        feature_dim: int | None = None
        for chunk_idx, chunk in enumerate(latents):
            if not torch.is_tensor(chunk):
                chunk = torch.as_tensor(chunk)
            if chunk.ndim != 2:
                raise ValueError(
                    f"Expected latent chunk {chunk_idx} with shape [N, D], got {tuple(chunk.shape)}."
                )
            if int(chunk.size(-1)) == 0:
                raise ValueError(f"Latent chunk {chunk_idx} has zero feature dimension.")
            feature_dim = feature_dim or int(chunk.size(-1))
            if int(chunk.size(-1)) != feature_dim:
                raise ValueError(
                    f"Latent chunk {chunk_idx} has feature dim {int(chunk.size(-1))}, expected {feature_dim}."
                )
            if int(chunk.size(0)) == 0:
                continue
            chunks.append(chunk.detach().to(dtype=torch.float32, device="cpu"))

        if feature_dim is None:
            raise ValueError("No latent chunks were provided.")
        if len(chunks) == 0:
            return torch.zeros((0, feature_dim), dtype=torch.float32)
        flat = torch.cat(chunks, dim=0).contiguous()

    if max_samples is not None:
        max_samples = int(max_samples)
        if max_samples < 1:
            raise ValueError("`max_samples` must be >= 1 when provided.")
        if int(flat.size(0)) > max_samples:
            generator = torch.Generator(device=flat.device)
            generator.manual_seed(int(seed))
            sample_indices = torch.randperm(int(flat.size(0)), generator=generator)[:max_samples]
            flat = flat.index_select(0, sample_indices)

    return flat


def assign_codes(
    latents: torch.Tensor,
    codebook: torch.Tensor,
    *,
    chunk_size: int = 4096,
) -> tuple[torch.Tensor, torch.Tensor]:
    latents = _ensure_2d_latents(latents, label="latents")
    codebook = _ensure_2d_latents(codebook, label="codebook")

    if int(latents.size(-1)) != int(codebook.size(-1)):
        raise ValueError(
            f"Latent dim {int(latents.size(-1))} does not match codebook dim {int(codebook.size(-1))}."
        )
    if chunk_size < 1:
        raise ValueError("`chunk_size` must be >= 1.")

    assignment_chunks: list[torch.Tensor] = []
    distance_chunks: list[torch.Tensor] = []
    for start in range(0, int(latents.size(0)), int(chunk_size)):
        chunk = latents[start : start + int(chunk_size)]
        distances = (
            chunk.pow(2).sum(dim=1, keepdim=True)
            - 2.0 * chunk @ codebook.t()
            + codebook.pow(2).sum(dim=1).unsqueeze(0)
        )
        min_distances, assignment_indices = distances.min(dim=1)
        assignment_chunks.append(assignment_indices)
        distance_chunks.append(min_distances)

    if len(assignment_chunks) == 0:
        return (
            torch.zeros((0,), dtype=torch.long),
            torch.zeros((0,), dtype=torch.float32),
        )

    return torch.cat(assignment_chunks, dim=0), torch.cat(distance_chunks, dim=0)


def summarize_code_assignments(
    assignment_indices: torch.Tensor,
    squared_distances: torch.Tensor,
    *,
    codebook_size: int,
) -> CodebookAssignmentSummary:
    assignment_indices = torch.as_tensor(assignment_indices, dtype=torch.long, device="cpu")
    squared_distances = torch.as_tensor(squared_distances, dtype=torch.float32, device="cpu")
    if codebook_size < 1:
        raise ValueError("`codebook_size` must be >= 1.")
    if assignment_indices.numel() != squared_distances.numel():
        raise ValueError("`assignment_indices` and `squared_distances` must have the same number of elements.")

    if assignment_indices.numel() == 0:
        return CodebookAssignmentSummary(
            codebook_perplexity=0.0,
            usage_fraction=0.0,
            dead_code_fraction=1.0,
            mean_squared_distance=0.0,
            max_squared_distance=0.0,
            num_points=0,
        )

    counts = torch.bincount(assignment_indices, minlength=int(codebook_size)).float()
    probs = counts / counts.sum().clamp_min(1.0)
    entropy = -(probs * probs.clamp_min(1e-12).log()).sum()
    usage_fraction = probs.gt(0).float().mean()
    mean_squared_distance = squared_distances.mean()
    max_squared_distance = squared_distances.max()
    return CodebookAssignmentSummary(
        codebook_perplexity=float(entropy.exp().item()),
        usage_fraction=float(usage_fraction.item()),
        dead_code_fraction=float((1.0 - usage_fraction).item()),
        mean_squared_distance=float(mean_squared_distance.item()),
        max_squared_distance=float(max_squared_distance.item()),
        num_points=int(assignment_indices.numel()),
    )


def fit_kmeans_codebook(
    latents: torch.Tensor,
    *,
    codebook_size: int,
    num_iters: int = 25,
    seed: int = 0,
    assignment_chunk_size: int = 4096,
) -> OfflineCodebook:
    samples = _ensure_2d_latents(latents, label="latents")
    if int(samples.size(0)) < 1:
        raise ValueError("Cannot fit a codebook with zero samples.")
    if codebook_size < 1:
        raise ValueError("`codebook_size` must be >= 1.")
    if num_iters < 1:
        raise ValueError("`num_iters` must be >= 1.")
    if int(samples.size(0)) < int(codebook_size):
        raise ValueError(
            f"Need at least `codebook_size` samples to fit the codebook, got {int(samples.size(0))} < {codebook_size}."
        )

    generator = torch.Generator(device=samples.device)
    generator.manual_seed(int(seed))
    init_indices = torch.randperm(int(samples.size(0)), generator=generator)[: int(codebook_size)]
    codes = samples.index_select(0, init_indices).clone()

    for _ in range(int(num_iters)):
        assignments, squared_distances = assign_codes(samples, codes, chunk_size=assignment_chunk_size)
        updated_codes = codes.clone()
        for code_idx in range(int(codebook_size)):
            member_mask = assignments.eq(code_idx)
            if bool(member_mask.any().item()):
                updated_codes[code_idx] = samples[member_mask].mean(dim=0)
            else:
                farthest_idx = int(torch.argmax(squared_distances).item())
                updated_codes[code_idx] = samples[farthest_idx]
        if torch.allclose(updated_codes, codes):
            codes = updated_codes
            break
        codes = updated_codes

    final_assignments, final_squared_distances = assign_codes(samples, codes, chunk_size=assignment_chunk_size)
    summary = summarize_code_assignments(
        final_assignments,
        final_squared_distances,
        codebook_size=int(codebook_size),
    )
    return OfflineCodebook(
        codes=codes,
        summary=summary,
        num_iters=int(num_iters),
        seed=int(seed),
    )


__all__ = [
    "CodebookAssignmentSummary",
    "OfflineCodebook",
    "assign_codes",
    "build_visual_code_tokens",
    "format_visual_code_token",
    "fit_kmeans_codebook",
    "get_visual_code_token_width",
    "stack_latent_samples",
    "summarize_code_assignments",
]
