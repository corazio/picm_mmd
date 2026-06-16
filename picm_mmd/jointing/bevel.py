from __future__ import annotations

import torch
from torch import nn


class ScoringNet(nn.Module):
    def __init__(self, embed_dim: int, hidden: int) -> None:
        super().__init__()
        self.src = nn.Linear(embed_dim, hidden, bias=False)
        self.dst = nn.Linear(embed_dim, hidden, bias=True)
        self.score = nn.Linear(hidden, 1, bias=True)
        nn.init.constant_(self.score.bias, -3.0)

    def forward(self, embeddings: torch.Tensor) -> torch.Tensor:
        left = self.src(embeddings)
        right = self.dst(embeddings)
        pre = torch.relu(left.unsqueeze(1) + right.unsqueeze(0))
        weight = torch.sigmoid(self.score(pre).squeeze(-1))
        off_diagonal = 1.0 - torch.eye(weight.shape[0], device=weight.device)
        return weight * off_diagonal
