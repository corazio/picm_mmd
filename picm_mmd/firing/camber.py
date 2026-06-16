from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from picm_mmd.firing.kiln import PointNetEncoder
from picm_mmd.firing.stave import (
    compliance_coefficient,
    mechano_activation,
    robin_residual,
    wall_normal,
    wall_shear_stress,
)
from picm_mmd.firing.steam import adaptive_ns_weight, navier_stokes_residual

_CHANNELS = 4


@dataclass
class PhysOutput:
    velocity: torch.Tensor
    pressure: torch.Tensor
    wss: torch.Tensor
    activation: torch.Tensor
    latent: torch.Tensor
    physics_loss: torch.Tensor
    data_loss: torch.Tensor
    ns_weight: torch.Tensor


class DeepONetDecoder(nn.Module):
    def __init__(self, latent_dim: int, trunk_dim: int) -> None:
        super().__init__()
        self.trunk = nn.Sequential(
            nn.Linear(3, trunk_dim),
            nn.Tanh(),
            nn.Linear(trunk_dim, trunk_dim),
            nn.Tanh(),
            nn.Linear(trunk_dim, trunk_dim),
            nn.Tanh(),
            nn.Linear(trunk_dim, trunk_dim),
        )
        self.branch = nn.Sequential(
            nn.Linear(latent_dim, trunk_dim),
            nn.Tanh(),
            nn.Linear(trunk_dim, trunk_dim),
            nn.Tanh(),
            nn.Linear(trunk_dim, trunk_dim * _CHANNELS),
        )
        self.bias = nn.Parameter(torch.zeros(_CHANNELS))
        self.trunk_dim = trunk_dim

    def forward(
        self, latent: torch.Tensor, coords: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        trunk = self.trunk(coords)
        branch = self.branch(latent).reshape(-1, self.trunk_dim, _CHANNELS)
        field = torch.einsum("bnd,bdc->bnc", trunk, branch) + self.bias
        return field[..., :3], field[..., 3:4]


class PhysShearNet(nn.Module):
    def __init__(
        self,
        trunk_dim: int,
        viscosity: float,
        density: float,
        background_compliance: float,
        tau_threshold: float,
        mech_temp: float,
    ) -> None:
        super().__init__()
        self.encoder = PointNetEncoder(in_dim=4)
        self.decoder = DeepONetDecoder(self.encoder.latent_dim, trunk_dim)
        self.viscosity = viscosity
        self.density = density
        self.background_compliance = background_compliance
        self.tau_threshold = tau_threshold
        self.mech_temp = mech_temp

    def forward(
        self,
        points: torch.Tensor,
        compliance: torch.Tensor,
        mutant: torch.Tensor,
        delta: torch.Tensor,
        wss_target: torch.Tensor | None = None,
        lambda_ns: float = 0.1,
        beta: float = 0.1,
    ) -> PhysOutput:
        coords = points.detach().clone().requires_grad_(True)
        features = torch.cat([coords, compliance.unsqueeze(-1)], dim=-1)
        latent = self.encoder(features)
        velocity, pressure = self.decoder(latent, coords)
        residual = navier_stokes_residual(velocity, pressure, coords, self.density, self.viscosity)
        normal = wall_normal(coords)
        wss = wall_shear_stress(velocity, coords, normal, self.viscosity)
        coefficient = compliance_coefficient(self.background_compliance, delta, mutant)
        boundary = robin_residual(velocity, pressure, normal, coefficient)
        physics_loss = residual + boundary
        if wss_target is None:
            data_loss = torch.zeros((), device=points.device)
        else:
            data_loss = F.mse_loss(wss, wss_target)
        weight = adaptive_ns_weight(lambda_ns, data_loss, physics_loss, beta)
        activation = mechano_activation(wss, self.tau_threshold, self.mech_temp)
        return PhysOutput(
            velocity=velocity,
            pressure=pressure,
            wss=wss,
            activation=activation,
            latent=latent,
            physics_loss=physics_loss,
            data_loss=data_loss,
            ns_weight=weight,
        )
