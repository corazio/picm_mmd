from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

FERRDB_CATEGORIES = 3
IMMPORT_CATEGORIES = 4


@dataclass(frozen=True)
class FerroCorpus:
    node_feat: torch.Tensor
    relations: torch.Tensor
    membership: torch.Tensor
    label: torch.Tensor
    truth_edges: torch.Tensor
    signal: torch.Tensor


def _membership(n_nodes: int, rng: np.random.Generator) -> np.ndarray:
    ferr = np.zeros((n_nodes, FERRDB_CATEGORIES), dtype=np.float64)
    imm = np.zeros((n_nodes, IMMPORT_CATEGORIES), dtype=np.float64)
    ferr[np.arange(n_nodes), rng.integers(0, FERRDB_CATEGORIES, n_nodes)] = 1.0
    imm[np.arange(n_nodes), rng.integers(0, IMMPORT_CATEGORIES, n_nodes)] = 1.0
    return np.concatenate([ferr, imm], axis=1)


def _relation_graphs(
    n_nodes: int, n_relations: int, density: float, rng: np.random.Generator
) -> np.ndarray:
    relations = np.zeros((n_relations, n_nodes, n_nodes), dtype=np.float64)
    for r in range(n_relations):
        adj = (rng.random((n_nodes, n_nodes)) < density).astype(np.float64)
        adj = np.maximum(adj, adj.T)
        np.fill_diagonal(adj, 0.0)
        relations[r] = adj
    return relations


def season_ferro_graph(
    *,
    n_samples: int,
    n_nodes: int,
    n_relations: int,
    signal_nodes: int,
    edge_density: float,
    mutant_fraction: float,
    seed: int,
) -> FerroCorpus:
    rng = np.random.default_rng(seed + 2)
    membership = _membership(n_nodes, rng)
    relations = _relation_graphs(n_nodes, n_relations, edge_density, rng)
    truth = (relations.sum(axis=0) > 0.0).astype(np.float64)
    signal = np.zeros(n_nodes, dtype=np.float64)
    chosen = rng.choice(n_nodes, size=min(signal_nodes, n_nodes), replace=False)
    signal[chosen] = 1.0
    label = (rng.random(n_samples) < mutant_fraction).astype(np.float64)
    base = rng.normal(0.0, 1.0, size=(n_samples, n_nodes))
    expr = base + (label[:, None] * signal[None, :]) * 1.5
    static = np.broadcast_to(membership, (n_samples, n_nodes, membership.shape[1]))
    node_feat = np.concatenate([expr[:, :, None], static], axis=2)
    return FerroCorpus(
        node_feat=torch.tensor(node_feat, dtype=torch.float32),
        relations=torch.tensor(relations, dtype=torch.float32),
        membership=torch.tensor(membership, dtype=torch.float32),
        label=torch.tensor(label, dtype=torch.float32),
        truth_edges=torch.tensor(truth, dtype=torch.float32),
        signal=torch.tensor(signal, dtype=torch.float32),
    )
