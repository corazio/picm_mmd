from __future__ import annotations

import torch
from torch import nn

_WIDTHS = (64, 128, 256, 256, 128, 64)


class PointNetEncoder(nn.Module):
    def __init__(self, in_dim: int = 4) -> None:
        super().__init__()
        widths = (in_dim, *_WIDTHS)
        self.point_mlp = nn.ModuleList(
            nn.Linear(widths[i], widths[i + 1]) for i in range(len(widths) - 1)
        )
        self.latent_dim = _WIDTHS[-1]

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        hidden = features
        for layer in self.point_mlp:
            hidden = torch.relu(layer(hidden))
        pooled, _ = hidden.max(dim=1)
        return pooled
