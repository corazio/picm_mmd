from __future__ import annotations

import numpy as np
import torch

from picm_mmd.proving.gauge import (
    causal_metrics,
    path_recovery,
    structural_hamming,
    structural_intervention,
)
from picm_mmd.proving.leaktest import (
    auroc,
    bootstrap_ci,
    permutation_test,
    r2_score,
)


def test_structural_hamming_counts_mismatches() -> None:
    truth = torch.tensor([[0.0, 1.0], [0.0, 0.0]])
    pred = torch.tensor([[0.0, 0.0], [1.0, 0.0]])
    assert structural_hamming(pred, truth) == 2.0


def test_causal_metrics_perfect() -> None:
    truth = torch.tensor([[0.0, 1.0], [0.0, 0.0]])
    metrics = causal_metrics(truth, truth)
    assert metrics["f1"] == 1.0


def test_auroc_separable() -> None:
    scores = torch.tensor([0.1, 0.2, 0.8, 0.9])
    labels = torch.tensor([0.0, 0.0, 1.0, 1.0])
    assert auroc(scores, labels) == 1.0
    assert auroc(1.0 - scores, labels) == 0.0


def test_r2_perfect() -> None:
    target = torch.tensor([1.0, 2.0, 3.0])
    assert abs(r2_score(target, target) - 1.0) < 1e-6


def test_structural_intervention_zero_when_identical() -> None:
    graph = torch.tensor([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [0.0, 0.0, 0.0]])
    assert structural_intervention(graph, graph) == 0.0


def test_path_recovery_strict() -> None:
    truth = torch.zeros(3, 3)
    truth[0, 1] = 1.0
    truth[1, 2] = 1.0
    layer = torch.tensor([0, 1, 2])
    assert path_recovery(truth, truth, layer)["strict"] == 1.0


def test_bootstrap_and_permutation() -> None:
    values = np.arange(50, dtype=np.float64)
    lower, upper = bootstrap_ci(values, n_resamples=200, alpha=0.05, seed=0)
    assert lower <= values.mean() <= upper
    same = permutation_test(values, values.copy(), n_permutations=200, seed=0)
    far = permutation_test(values, values + 100.0, n_permutations=200, seed=0)
    assert same > far
