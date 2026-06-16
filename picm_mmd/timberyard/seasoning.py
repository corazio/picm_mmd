from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch


@dataclass(frozen=True)
class CausalCorpus:
    expression: torch.Tensor
    mutation: torch.Tensor
    layer: torch.Tensor
    rnf213: int
    truth: torch.Tensor
    prior_mask: torch.Tensor


def _block_layers(n_genes: int, n_mechano: int, n_ferro: int) -> np.ndarray:
    n_genetic = n_genes - n_mechano - n_ferro
    if n_genetic < 1:
        raise ValueError("n_genes must exceed n_mechano + n_ferro")
    layer = np.empty(n_genes, dtype=np.int64)
    layer[:n_genetic] = 0
    layer[n_genetic : n_genetic + n_mechano] = 1
    layer[n_genetic + n_mechano :] = 2
    return layer


def _plant_dag(layer: np.ndarray, density: float, rng: np.random.Generator) -> np.ndarray:
    n = layer.shape[0]
    weight = np.zeros((n, n), dtype=np.float64)
    for j in range(1, n):
        eligible = np.flatnonzero(layer[:j] <= layer[j])
        if eligible.size == 0:
            continue
        keep = rng.random(eligible.size) < density
        parents = eligible[keep]
        if parents.size == 0 and layer[j] > 0:
            parents = eligible[rng.integers(0, eligible.size, size=1)]
        signs = rng.choice(np.array([-1.0, 1.0]), size=parents.size)
        weight[parents, j] = signs * rng.uniform(0.4, 0.9, size=parents.size)
    return weight


def _generate_expression(
    weight: np.ndarray, mutation: np.ndarray, rng: np.random.Generator
) -> np.ndarray:
    n_genes = weight.shape[0]
    n_samples = mutation.shape[0]
    expr = np.zeros((n_samples, n_genes), dtype=np.float64)
    expr[:, 0] = rng.normal(0.0, 1.0, size=n_samples) + 0.8 * (2.0 * mutation - 1.0)
    for j in range(1, n_genes):
        drive = expr[:, :j] @ weight[:j, j]
        expr[:, j] = np.tanh(drive) + rng.normal(0.0, 0.3, size=n_samples)
    expr -= expr.mean(axis=0, keepdims=True)
    scale = expr.std(axis=0, keepdims=True)
    scale[scale < 1e-6] = 1.0
    return expr / scale


def _string_prior(
    truth: np.ndarray, recall: float, noise: float, rng: np.random.Generator
) -> np.ndarray:
    n = truth.shape[0]
    mask = np.zeros((n, n), dtype=np.float64)
    rows, cols = np.nonzero(truth)
    keep = rng.random(rows.size) < recall
    mask[rows[keep], cols[keep]] = 1.0
    mask[cols[keep], rows[keep]] = 1.0
    extra = rng.random((n, n)) < noise
    mask[extra] = 1.0
    mask = np.maximum(mask, mask.T)
    np.fill_diagonal(mask, 0.0)
    return mask


def season_transcriptome(
    *,
    n_samples: int,
    n_genes: int,
    n_mechano: int,
    n_ferro: int,
    density: float,
    prior_recall: float,
    prior_noise: float,
    mutant_fraction: float,
    seed: int,
) -> CausalCorpus:
    rng = np.random.default_rng(seed)
    layer = _block_layers(n_genes, n_mechano, n_ferro)
    weight = _plant_dag(layer, density, rng)
    mutation = (rng.random(n_samples) < mutant_fraction).astype(np.float64)
    expr = _generate_expression(weight, mutation, rng)
    truth = (np.abs(weight) > 0.0).astype(np.float64)
    prior = _string_prior(truth, prior_recall, prior_noise, rng)
    return CausalCorpus(
        expression=torch.tensor(expr, dtype=torch.float32),
        mutation=torch.tensor(mutation, dtype=torch.float32),
        layer=torch.tensor(layer, dtype=torch.long),
        rnf213=0,
        truth=torch.tensor(truth, dtype=torch.float32),
        prior_mask=torch.tensor(prior, dtype=torch.float32),
    )
