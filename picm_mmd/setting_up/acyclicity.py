from __future__ import annotations

from dataclasses import dataclass

import torch


def dag_penalty(weight: torch.Tensor) -> torch.Tensor:
    product = weight * weight
    exponential = torch.matrix_exp(product)
    return exponential.diagonal(dim1=-2, dim2=-1).sum() - weight.shape[0]


@dataclass
class LagrangianState:
    rho: float
    rho_max: float
    multiplier: float = 0.0

    def ascend(self, h_value: float) -> None:
        self.multiplier += self.rho * h_value

    def tighten(self) -> None:
        self.rho = min(self.rho * 2.0, self.rho_max)
