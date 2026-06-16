from __future__ import annotations

import torch
from torch import nn


class SharedLatent(nn.Module):
    def __init__(self, embed_dim: int) -> None:
        super().__init__()
        self.compliance_map = nn.Linear(embed_dim, 1)

    def compliance_perturbation(self, embeddings: torch.Tensor, rnf213: int) -> torch.Tensor:
        anchor = embeddings[rnf213]
        return torch.sigmoid(self.compliance_map(anchor)).squeeze(-1)

    def activation_feature(self, node_feat: torch.Tensor, activation: torch.Tensor) -> torch.Tensor:
        column = activation.reshape(1, 1, 1).expand(node_feat.shape[0], node_feat.shape[1], 1)
        return torch.cat([node_feat, column], dim=-1)
