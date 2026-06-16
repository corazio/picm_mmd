from __future__ import annotations

import os
from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np
import torch

from picm_mmd.bench.settings import StockSettings
from picm_mmd.timberyard.billets import HemoCorpus, season_geometries
from picm_mmd.timberyard.seasoning import CausalCorpus, season_transcriptome
from picm_mmd.timberyard.tallies import FerroCorpus, season_ferro_graph


@dataclass(frozen=True)
class Splits:
    train: torch.Tensor
    val: torch.Tensor
    test: torch.Tensor


@dataclass(frozen=True)
class Corpus:
    causal: CausalCorpus
    hemo: HemoCorpus
    ferro: FerroCorpus
    hemo_splits: Splits


def split_indices(n: int, fractions: tuple[float, float, float], seed: int) -> Splits:
    rng = np.random.default_rng(seed + 7)
    order = rng.permutation(n)
    n_train = int(round(fractions[0] * n))
    n_val = int(round(fractions[1] * n))
    train = order[:n_train]
    val = order[n_train : n_train + n_val]
    test = order[n_train + n_val :]
    return Splits(
        train=torch.tensor(train, dtype=torch.long),
        val=torch.tensor(val, dtype=torch.long),
        test=torch.tensor(test, dtype=torch.long),
    )


def minibatches(n: int, batch_size: int, seed: int) -> Iterator[torch.Tensor]:
    rng = np.random.default_rng(seed)
    order = rng.permutation(n)
    for start in range(0, n, batch_size):
        chunk = order[start : start + batch_size]
        yield torch.tensor(chunk, dtype=torch.long)


def prepare(stock: StockSettings, seed: int) -> Corpus:
    causal = season_transcriptome(
        n_samples=stock.n_samples,
        n_genes=stock.n_genes,
        n_mechano=stock.n_mechano,
        n_ferro=stock.n_ferro,
        density=stock.edge_density,
        prior_recall=stock.prior_recall,
        prior_noise=stock.prior_noise,
        mutant_fraction=stock.mutant_fraction,
        seed=seed,
    )
    hemo = season_geometries(
        n_geometries=stock.n_geometries,
        n_points=stock.n_points,
        mutant_fraction=stock.mutant_fraction,
        seed=seed,
    )
    ferro = season_ferro_graph(
        n_samples=stock.n_samples,
        n_nodes=stock.ferro_nodes,
        n_relations=stock.ferro_relations,
        signal_nodes=stock.ferro_signal,
        edge_density=stock.edge_density,
        mutant_fraction=stock.mutant_fraction,
        seed=seed,
    )
    hemo_splits = split_indices(stock.n_geometries, (0.8, 0.1, 0.1), seed)
    return Corpus(causal=causal, hemo=hemo, ferro=ferro, hemo_splits=hemo_splits)


def has_manifest(path: str | None) -> bool:
    return bool(path) and os.path.isfile(str(path))
