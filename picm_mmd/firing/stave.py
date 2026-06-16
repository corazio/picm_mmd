from __future__ import annotations

import torch

from picm_mmd.firing.steam import _gradient


def wall_normal(coords: torch.Tensor) -> torch.Tensor:
    radial = torch.stack([coords[..., 0], coords[..., 1], torch.zeros_like(coords[..., 2])], dim=-1)
    return radial / (radial.norm(dim=-1, keepdim=True) + 1e-8)


def wall_shear_stress(
    velocity: torch.Tensor, coords: torch.Tensor, normal: torch.Tensor, viscosity: float
) -> torch.Tensor:
    rows = [_gradient(velocity[..., c], coords) for c in range(3)]
    jacobian = torch.stack(rows, dim=-2)
    strain = jacobian + jacobian.transpose(-1, -2)
    traction = viscosity * torch.einsum("bncj,bnj->bnc", strain, normal)
    axial = (traction * normal).sum(dim=-1, keepdim=True) * normal
    tangential = traction - axial
    return tangential.norm(dim=-1)


def compliance_coefficient(
    background: float, delta: torch.Tensor, mutant: torch.Tensor
) -> torch.Tensor:
    return background * (1.0 + delta * mutant)


def robin_residual(
    velocity: torch.Tensor,
    pressure: torch.Tensor,
    normal: torch.Tensor,
    compliance: torch.Tensor,
    external_pressure: float = 0.0,
) -> torch.Tensor:
    flux = (velocity * normal).sum(dim=-1)
    target = compliance.unsqueeze(-1) * (pressure[..., 0] - external_pressure)
    return (flux - target).pow(2).mean()


def mechano_activation(wss: torch.Tensor, threshold: float, temperature: float) -> torch.Tensor:
    return torch.sigmoid((wss - threshold) / temperature)
