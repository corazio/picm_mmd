from __future__ import annotations

import math


def coupling_gamma(epoch: int, warmup: int, coupling_epochs: int) -> float:
    if epoch < warmup:
        return 0.0
    if epoch < warmup + coupling_epochs:
        return (epoch - warmup) / coupling_epochs
    return 1.0


def gumbel_temperature(epoch: int, total: int, start: float, end: float) -> float:
    fraction = min(epoch / max(total - 1, 1), 1.0)
    return start + (end - start) * fraction


def cosine_lr(epoch: int, total: int, base: float, minimum: float) -> float:
    fraction = min(epoch / max(total - 1, 1), 1.0)
    return minimum + 0.5 * (base - minimum) * (1.0 + math.cos(math.pi * fraction))
