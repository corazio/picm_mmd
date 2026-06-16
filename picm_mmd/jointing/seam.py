from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn

from picm_mmd.jointing.bevel import ScoringNet
from picm_mmd.jointing.croze import apply_prior_mask
from picm_mmd.jointing.lattice import LatticeEncoder


@dataclass
class CausalOutput:
    adjacency: torch.Tensor
    embeddings: torch.Tensor
    loss: torch.Tensor


def layer_mask(layer: torch.Tensor) -> torch.Tensor:
    source = layer.unsqueeze(1)
    target = layer.unsqueeze(0)
    return (source <= target).to(torch.float32)


class StructuralEquation(nn.Module):
    def __init__(self, hidden: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(1, hidden),
            nn.GELU(),
            nn.Linear(hidden, 1),
        )

    def forward(self, parent_signal: torch.Tensor) -> torch.Tensor:
        flat = parent_signal.reshape(-1, 1)
        return self.net(flat).reshape(parent_signal.shape)


def causal_nll(
    observed: torch.Tensor, predicted: torch.Tensor, log_variance: torch.Tensor
) -> torch.Tensor:
    variance = torch.exp(log_variance)
    residual = (observed - predicted) ** 2 / variance
    return 0.5 * (residual + log_variance).mean()


class CausalMechNet(nn.Module):
    def __init__(
        self,
        n_samples: int,
        n_genes: int,
        embed_dim: int,
        n_layers: int,
        prior_alpha: float,
        equation_hidden: int = 32,
        score_hidden: int = 64,
    ) -> None:
        super().__init__()
        self.prior_alpha = prior_alpha
        self.encoder = LatticeEncoder(n_samples, embed_dim, n_layers)
        self.scoring = ScoringNet(embed_dim, score_hidden)
        self.equation = StructuralEquation(equation_hidden)
        self.log_variance = nn.Parameter(torch.zeros(n_genes))

    def forward(
        self,
        expression: torch.Tensor,
        prior_mask: torch.Tensor,
        layer: torch.Tensor,
    ) -> CausalOutput:
        features = expression.t()
        embeddings = self.encoder(features, prior_mask)
        raw = self.scoring(embeddings)
        masked = apply_prior_mask(raw, prior_mask, self.prior_alpha)
        adjacency = masked * layer_mask(layer)
        parent_signal = expression @ adjacency
        predicted = self.equation(parent_signal)
        loss = causal_nll(expression, predicted, self.log_variance)
        return CausalOutput(adjacency=adjacency, embeddings=embeddings, loss=loss)
