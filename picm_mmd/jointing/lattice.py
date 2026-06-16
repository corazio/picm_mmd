from __future__ import annotations

import torch
from torch import nn


class LatticeEncoder(nn.Module):
    def __init__(self, in_dim: int, embed_dim: int, n_layers: int) -> None:
        super().__init__()
        self.project = nn.Linear(in_dim, embed_dim)
        self.self_lin = nn.ModuleList(nn.Linear(embed_dim, embed_dim) for _ in range(n_layers))
        self.neigh_lin = nn.ModuleList(nn.Linear(embed_dim, embed_dim) for _ in range(n_layers))
        self.norms = nn.ModuleList(nn.LayerNorm(embed_dim) for _ in range(n_layers))

    def forward(self, features: torch.Tensor, adjacency: torch.Tensor) -> torch.Tensor:
        degree = adjacency.sum(dim=1, keepdim=True).clamp_min(1.0)
        normalized = adjacency / degree
        hidden = self.project(features)
        for self_lin, neigh_lin, norm in zip(
            self.self_lin, self.neigh_lin, self.norms, strict=True
        ):
            aggregated = normalized @ hidden
            updated = torch.relu(self_lin(hidden) + neigh_lin(aggregated))
            hidden = norm(updated + hidden)
        return hidden
