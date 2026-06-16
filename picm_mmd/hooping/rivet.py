from __future__ import annotations

import torch
from torch import nn

_EPS = 1e-9


def gumbel_softmax_binary(
    probability: torch.Tensor, temperature: float, hard: bool
) -> torch.Tensor:
    logits = torch.stack(
        [torch.log(probability + _EPS), torch.log(1.0 - probability + _EPS)], dim=-1
    )
    noise = -torch.log(-torch.log(torch.rand_like(logits) + _EPS) + _EPS)
    soft = torch.softmax((logits + noise) / temperature, dim=-1)[..., 0]
    if hard:
        chosen = (soft > 0.5).to(soft.dtype)
        return (chosen - soft).detach() + soft
    return soft


class EdgeMasker(nn.Module):
    def __init__(self, n_nodes: int, dim: int = 16) -> None:
        super().__init__()
        self.embed = nn.Parameter(torch.randn(n_nodes, dim) * 0.1)
        self.scale = nn.Parameter(torch.ones(()))

    def edge_probability(self) -> torch.Tensor:
        return torch.sigmoid(self.scale * (self.embed @ self.embed.t()))

    def forward(
        self, adjacency: torch.Tensor, temperature: float, hard: bool = False
    ) -> torch.Tensor:
        mask = gumbel_softmax_binary(self.edge_probability(), temperature, hard)
        return mask * adjacency
