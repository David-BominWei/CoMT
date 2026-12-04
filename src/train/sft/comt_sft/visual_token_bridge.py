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


class VisualTokenBridge(nn.Module):
    def __init__(
        self,
        *,
        hidden_size: int,
        total_budget: int = 6,
        depth_budget: int = 2,
        sam_budget: int = 4,
        student_mode: str = "soft",
    ) -> None:
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.total_budget = int(total_budget)
        self.depth_budget = int(depth_budget)
        self.sam_budget = int(sam_budget)
        self.student_mode = str(student_mode).strip().lower()
        if self.total_budget < 1:
            raise ValueError("`total_budget` must be >= 1.")
        if self.depth_budget < 0 or self.sam_budget < 0:
            raise ValueError("`depth_budget` and `sam_budget` must be >= 0.")
        if self.depth_budget + self.sam_budget > self.total_budget:
            raise ValueError("`depth_budget + sam_budget` must be <= `total_budget`.")
        if self.student_mode not in {"continuous", "soft"}:
            raise ValueError("`student_mode` must be one of: continuous, soft.")

        self.depth_to_hidden = nn.Linear(self.hidden_size, self.hidden_size)
        self.sam_to_hidden = nn.Linear(self.hidden_size, self.hidden_size)
        self.depth_student_adapter = nn.Sequential(
            nn.Linear(self.hidden_size, self.hidden_size),
            nn.SiLU(),
            nn.Linear(self.hidden_size, self.hidden_size),
        )
        self.sam_student_adapter = nn.Sequential(
            nn.Linear(self.hidden_size, self.hidden_size),
            nn.SiLU(),
            nn.Linear(self.hidden_size, self.hidden_size),
        )
        self.branch_type_embeddings = nn.Embedding(2, self.hidden_size)
        self.position_embeddings = nn.Embedding(self.total_budget, self.hidden_size)
        self.null_token = nn.Parameter(torch.zeros(self.hidden_size))

    def _coerce_tokens(self, tokens: torch.Tensor | None) -> torch.Tensor | None:
        if tokens is None:
            return None
        if not torch.is_tensor(tokens):
            tokens = torch.as_tensor(tokens)
        if tokens.numel() == 0:
            return tokens.reshape(0, self.hidden_size)
        if tokens.dim() == 1:
            tokens = tokens.unsqueeze(0)
        if tokens.dim() != 2 or int(tokens.size(-1)) != self.hidden_size:
            raise ValueError(
                f"Expected tokens with shape [N, {self.hidden_size}] or [{self.hidden_size}], got {tuple(tokens.shape)}."
            )
        return tokens.float()

    def _project_branch_tokens(self, tokens: torch.Tensor | None, *, branch: str) -> torch.Tensor:
        tokens = self._coerce_tokens(tokens)
        if tokens is None or tokens.numel() == 0:
            weight = self.depth_to_hidden.weight if branch == "depth" else self.sam_to_hidden.weight
            return weight.new_zeros((0, self.hidden_size))
        if branch == "depth":
            return self.depth_to_hidden(tokens)
        if branch == "sam":
            return self.sam_to_hidden(tokens)
        raise ValueError(f"Unsupported branch: {branch!r}.")

    def _apply_student_mode(self, tokens: torch.Tensor, *, branch: str) -> torch.Tensor:
        if tokens.numel() == 0 or self.student_mode == "continuous":
            return tokens
        if branch == "depth":
            return tokens + self.depth_student_adapter(tokens)
        if branch == "sam":
            return tokens + self.sam_student_adapter(tokens)
        raise ValueError(f"Unsupported branch: {branch!r}.")

    def _truncate_branch_tokens(self, tokens: torch.Tensor, *, budget: int) -> torch.Tensor:
        if budget < 1 or tokens.numel() == 0:
            return tokens.new_zeros((0, self.hidden_size))
        return tokens[:budget]

    def merge_branch_tokens(
        self,
        *,
        depth_tokens: torch.Tensor | None,
        sam_tokens: torch.Tensor | None,
    ) -> torch.Tensor:
        depth_tokens = self._truncate_branch_tokens(
            self._project_branch_tokens(depth_tokens, branch="depth"),
            budget=self.depth_budget,
        )
        sam_tokens = self._truncate_branch_tokens(
            self._project_branch_tokens(sam_tokens, branch="sam"),
            budget=self.sam_budget,
        )

        merged = []
        if depth_tokens.numel() > 0:
            branch_embed = self.branch_type_embeddings.weight[0].unsqueeze(0)
            merged.append(depth_tokens + branch_embed)
        if sam_tokens.numel() > 0:
            branch_embed = self.branch_type_embeddings.weight[1].unsqueeze(0)
            merged.append(sam_tokens + branch_embed)
        if len(merged) == 0:
            return self.null_token.new_zeros((0, self.hidden_size))
        return torch.cat(merged, dim=0)

    def pad_or_truncate_tokens(self, tokens: torch.Tensor) -> torch.Tensor:
        tokens = self._coerce_tokens(tokens)
        if tokens is None or tokens.numel() == 0:
            tokens = self.null_token.unsqueeze(0).expand(self.total_budget, -1)
        elif int(tokens.size(0)) < self.total_budget:
            pad_count = self.total_budget - int(tokens.size(0))
            pad_tokens = self.null_token.unsqueeze(0).expand(pad_count, -1)
            tokens = torch.cat((tokens, pad_tokens), dim=0)
        else:
            tokens = tokens[: self.total_budget]

        position_ids = torch.arange(self.total_budget, device=tokens.device, dtype=torch.long)
        return tokens + self.position_embeddings(position_ids)

    def forward_teacher(
        self,
        *,
        depth_tokens: torch.Tensor | None = None,
        sam_tokens: torch.Tensor | None = None,
    ) -> torch.Tensor:
        merged = self.merge_branch_tokens(depth_tokens=depth_tokens, sam_tokens=sam_tokens)
        return self.pad_or_truncate_tokens(merged)

    def forward_student(
        self,
        *,
        depth_tokens: torch.Tensor | None = None,
        sam_tokens: torch.Tensor | None = None,
    ) -> torch.Tensor:
        depth_tokens = self._apply_student_mode(
            self._project_branch_tokens(depth_tokens, branch="depth"),
            branch="depth",
        )
        sam_tokens = self._apply_student_mode(
            self._project_branch_tokens(sam_tokens, branch="sam"),
            branch="sam",
        )
        depth_tokens = self._truncate_branch_tokens(depth_tokens, budget=self.depth_budget)
        sam_tokens = self._truncate_branch_tokens(sam_tokens, budget=self.sam_budget)

        merged = []
        if depth_tokens.numel() > 0:
            merged.append(depth_tokens + self.branch_type_embeddings.weight[0].unsqueeze(0))
        if sam_tokens.numel() > 0:
            merged.append(sam_tokens + self.branch_type_embeddings.weight[1].unsqueeze(0))
        if len(merged) == 0:
            tokens = self.null_token.new_zeros((0, self.hidden_size))
        else:
            tokens = torch.cat(merged, dim=0)
        return self.pad_or_truncate_tokens(tokens)

    def build_teacher_inline_states(
        self,
        *,
        depth_tokens: torch.Tensor | None = None,
        sam_tokens: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        depth_states = self._project_branch_tokens(depth_tokens, branch="depth")
        sam_states = self._project_branch_tokens(sam_tokens, branch="sam")
        if depth_states.numel() > 0:
            depth_states = depth_states + self.branch_type_embeddings.weight[0].unsqueeze(0)
        if sam_states.numel() > 0:
            sam_states = sam_states + self.branch_type_embeddings.weight[1].unsqueeze(0)
        return {
            "depth": depth_states,
            "sam": sam_states,
        }


__all__ = ["VisualTokenBridge"]
