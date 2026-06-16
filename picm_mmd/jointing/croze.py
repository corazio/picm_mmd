from __future__ import annotations

import torch


def apply_prior_mask(weight: torch.Tensor, mask: torch.Tensor, alpha: float) -> torch.Tensor:
    return weight * (alpha + (1.0 - alpha) * mask)
