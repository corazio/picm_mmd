from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from picm_mmd.hooping.band import RelationalAttentionLayer
from picm_mmd.hooping.rivet import EdgeMasker


@dataclass
class FerroOutput:
    logits: torch.Tensor
    edge_mask: torch.Tensor
    node_repr: torch.Tensor
    loss: torch.Tensor


class AttentiveReadout(nn.Module):
    def __init__(self, hidden: int) -> None:
        super().__init__()
        self.gate = nn.Linear(hidden, 1)

    def forward(self, node_repr: torch.Tensor) -> torch.Tensor:
        weights = torch.softmax(self.gate(node_repr), dim=1)
        return (weights * node_repr).sum(dim=1)


def ferro_bce(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    return F.binary_cross_entropy_with_logits(logits, labels)


class FerroImmuneGraph(nn.Module):
    def __init__(
        self,
        in_dim: int,
        hidden: int,
        heads: int,
        n_layers: int,
        n_relations: int,
        n_nodes: int,
    ) -> None:
        super().__init__()
        dims = [in_dim] + [hidden] * n_layers
        self.layers = nn.ModuleList(
            RelationalAttentionLayer(dims[i], dims[i + 1], heads, n_relations)
            for i in range(n_layers)
        )
        self.masker = EdgeMasker(n_nodes)
        self.readout = AttentiveReadout(hidden)
        self.head = nn.Linear(hidden, 1)

    def forward(
        self,
        node_feat: torch.Tensor,
        relations: torch.Tensor,
        temperature: float,
        labels: torch.Tensor | None = None,
        hard: bool = False,
    ) -> FerroOutput:
        candidate = (relations.sum(dim=0) > 0).to(node_feat.dtype)
        mask = self.masker(candidate, temperature, hard)
        hidden = node_feat
        for layer in self.layers:
            hidden = layer(hidden, relations, mask)
        graph_repr = self.readout(hidden)
        logits = self.head(graph_repr).squeeze(-1)
        if labels is None:
            loss = torch.zeros((), device=node_feat.device)
        else:
            loss = ferro_bce(logits, labels)
        return FerroOutput(logits=logits, edge_mask=mask, node_repr=hidden, loss=loss)
