import torch
import torch.nn as nn


class PointerProjector(nn.Module):
    """Teacher-forced <point> pointer by feature regression.

    Projects the hidden state of a <point> token through an MLP. The output is cosine-aligned to the mean pad
    hidden state of the SAM span it refers to (a detached target). So the <point> token learns to predict the
    feature of the object it points at.
    """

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
        return self.net(query_hs.to(dtype))  # (n_ptr, hidden_size)
