from __future__ import annotations

import numpy as np
import torch


def r2_score(prediction: torch.Tensor, target: torch.Tensor) -> float:
    residual = ((prediction - target) ** 2).sum()
    variance = ((target - target.mean()) ** 2).sum()
    return float(1.0 - residual / (variance + 1e-12))


def mean_absolute_error(prediction: torch.Tensor, target: torch.Tensor) -> float:
    return float((prediction - target).abs().mean())


def local_r2(
    prediction: torch.Tensor, target: torch.Tensor, points: torch.Tensor, band: float
) -> float:
    near = points[..., 2].abs() < band
    if near.sum() == 0:
        return float("nan")
    return r2_score(prediction[near], target[near])


def wss_metrics(
    prediction: torch.Tensor,
    target: torch.Tensor,
    points: torch.Tensor,
    ns_residual: float,
    band: float = 1.0,
) -> dict[str, float]:
    return {
        "r2": r2_score(prediction, target),
        "mae": mean_absolute_error(prediction, target),
        "local_r2": local_r2(prediction, target, points, band),
        "ns_residual": ns_residual,
    }


def auroc(scores: torch.Tensor, labels: torch.Tensor) -> float:
    score = scores.detach().cpu().numpy()
    label = labels.detach().cpu().numpy()
    positives = score[label > 0.5]
    negatives = score[label <= 0.5]
    if positives.size == 0 or negatives.size == 0:
        return float("nan")
    order = np.argsort(np.concatenate([positives, negatives]))
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, order.size + 1)
    rank_sum = ranks[: positives.size].sum()
    return float(
        (rank_sum - positives.size * (positives.size + 1) / 2.0) / (positives.size * negatives.size)
    )


def accuracy(logits: torch.Tensor, labels: torch.Tensor) -> float:
    predicted = (torch.sigmoid(logits) > 0.5).to(labels.dtype)
    return float((predicted == labels).float().mean())


def classification_metrics(logits: torch.Tensor, labels: torch.Tensor) -> dict[str, float]:
    return {
        "auroc": auroc(torch.sigmoid(logits), labels),
        "accuracy": accuracy(logits, labels),
    }


def permutation_test(
    group_a: np.ndarray, group_b: np.ndarray, n_permutations: int, seed: int
) -> float:
    rng = np.random.default_rng(seed)
    observed = abs(group_a.mean() - group_b.mean())
    pooled = np.concatenate([group_a, group_b])
    size = group_a.size
    count = 0
    for _ in range(n_permutations):
        rng.shuffle(pooled)
        diff = abs(pooled[:size].mean() - pooled[size:].mean())
        if diff >= observed:
            count += 1
    return (count + 1) / (n_permutations + 1)


def bootstrap_ci(
    values: np.ndarray, n_resamples: int, alpha: float, seed: int
) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    means = np.empty(n_resamples, dtype=np.float64)
    for i in range(n_resamples):
        sample = rng.choice(values, size=values.size, replace=True)
        means[i] = sample.mean()
    lower = float(np.quantile(means, alpha / 2.0))
    upper = float(np.quantile(means, 1.0 - alpha / 2.0))
    return lower, upper
