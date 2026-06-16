from __future__ import annotations

import torch


def binarize(weight: torch.Tensor, threshold: float) -> torch.Tensor:
    return (weight.abs() > threshold).to(torch.float32)


def causal_metrics(pred: torch.Tensor, truth: torch.Tensor) -> dict[str, float]:
    true_positive = float((pred * truth).sum())
    predicted = float(pred.sum())
    actual = float(truth.sum())
    precision = true_positive / predicted if predicted > 0 else 0.0
    recall = true_positive / actual if actual > 0 else 0.0
    denom = precision + recall
    f1 = 2.0 * precision * recall / denom if denom > 0 else 0.0
    return {"precision": precision, "recall": recall, "f1": f1}


def structural_hamming(pred: torch.Tensor, truth: torch.Tensor) -> float:
    missing = float(((pred == 0) & (truth == 1)).sum())
    extra = float(((pred == 1) & (truth == 0)).sum())
    return missing + extra


def _reachability(adjacency: torch.Tensor) -> torch.Tensor:
    n = adjacency.shape[0]
    reach = (adjacency > 0).to(torch.float32)
    for _ in range(n):
        updated = torch.clamp(reach + reach @ reach, max=1.0)
        if torch.equal(updated, reach):
            break
        reach = updated
    return reach


def structural_intervention(pred: torch.Tensor, truth: torch.Tensor) -> float:
    reach_pred = _reachability(pred)
    reach_truth = _reachability(truth)
    return float((reach_pred != reach_truth).sum())


def path_recovery(pred: torch.Tensor, truth: torch.Tensor, layer: torch.Tensor) -> dict[str, float]:
    genetic = torch.nonzero(layer == 0, as_tuple=False).flatten()
    mechano = torch.nonzero(layer == 1, as_tuple=False).flatten()
    ferro = torch.nonzero(layer == 2, as_tuple=False).flatten()
    total = 0
    strict = 0
    partial = 0
    for i in genetic.tolist():
        for j in mechano.tolist():
            if truth[i, j] == 0:
                continue
            for k in ferro.tolist():
                if truth[j, k] == 0:
                    continue
                total += 1
                first = pred[i, j] > 0
                second = pred[j, k] > 0
                if first and second:
                    strict += 1
                if first or second:
                    partial += 1
    if total == 0:
        return {"strict": 0.0, "partial": 0.0}
    return {"strict": strict / total, "partial": partial / total}
