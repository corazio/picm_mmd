from __future__ import annotations

import torch


def _gradient(outputs: torch.Tensor, inputs: torch.Tensor) -> torch.Tensor:
    grad = torch.autograd.grad(outputs.sum(), inputs, create_graph=True, retain_graph=True)[0]
    return grad


def navier_stokes_residual(
    velocity: torch.Tensor,
    pressure: torch.Tensor,
    coords: torch.Tensor,
    density: float,
    viscosity: float,
) -> torch.Tensor:
    jacobian = []
    for c in range(3):
        jacobian.append(_gradient(velocity[..., c], coords))
    stacked = torch.stack(jacobian, dim=-2)
    divergence = stacked[..., 0, 0] + stacked[..., 1, 1] + stacked[..., 2, 2]
    convective = torch.einsum("bnj,bncj->bnc", velocity, stacked)
    lap_components = []
    for c in range(3):
        total = torch.zeros_like(velocity[..., c])
        for j in range(3):
            total = total + _gradient(stacked[..., c, j], coords)[..., j]
        lap_components.append(total)
    laplacian = torch.stack(lap_components, dim=-1)
    grad_pressure = _gradient(pressure[..., 0], coords)
    momentum = density * convective + grad_pressure - viscosity * laplacian
    return momentum.pow(2).mean() + divergence.pow(2).mean()


def adaptive_ns_weight(
    base: float, data_loss: torch.Tensor, physics_loss: torch.Tensor, beta: float
) -> torch.Tensor:
    ratio = data_loss.detach() / (physics_loss.detach() + 1e-8)
    return base * torch.exp(-beta * ratio)
