from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch


@dataclass(frozen=True)
class HemoCorpus:
    points: torch.Tensor
    compliance: torch.Tensor
    inlet: torch.Tensor
    mutant: torch.Tensor
    wss: torch.Tensor


def _bifurcation_cloud(
    n_points: int, angle: float, diameter: float, ratio: float, rng: np.random.Generator
) -> np.ndarray:
    half = n_points // 2
    rest = n_points - half
    radius = diameter / 2.0
    coords = np.empty((n_points, 3), dtype=np.float64)
    s_a = rng.random(half)
    s_b = rng.random(rest)
    dir_a = np.array([np.sin(angle / 2.0), 0.0, np.cos(angle / 2.0)])
    dir_b = np.array([-np.sin(angle / 2.0), 0.0, np.cos(angle / 2.0)])
    ring_a = rng.normal(0.0, radius * ratio, size=(half, 3))
    ring_b = rng.normal(0.0, radius * ratio, size=(rest, 3))
    coords[:half] = s_a[:, None] * dir_a[None, :] * diameter * 4.0 + ring_a
    coords[half:] = s_b[:, None] * dir_b[None, :] * diameter * 4.0 + ring_b
    return coords


def _wss_field(coords: np.ndarray, compliance: np.ndarray, speed: float) -> np.ndarray:
    axial = np.sqrt(coords[:, 0] ** 2 + coords[:, 1] ** 2) + 0.3
    apex = np.exp(-(coords[:, 2] ** 2) / 0.5)
    field = speed * (0.8 + 0.6 * compliance) / axial * (1.0 - 0.4 * apex)
    return 0.5 + 2.5 * (field - field.min()) / (np.ptp(field) + 1e-8)


def season_geometries(
    *,
    n_geometries: int,
    n_points: int,
    mutant_fraction: float,
    seed: int,
) -> HemoCorpus:
    rng = np.random.default_rng(seed + 1)
    points = np.empty((n_geometries, n_points, 3), dtype=np.float64)
    compliance = np.empty((n_geometries, n_points), dtype=np.float64)
    inlet = np.empty((n_geometries, 3), dtype=np.float64)
    mutant = (rng.random(n_geometries) < mutant_fraction).astype(np.float64)
    wss = np.empty((n_geometries, n_points), dtype=np.float64)
    for b in range(n_geometries):
        angle = rng.uniform(np.deg2rad(20.0), np.deg2rad(60.0))
        diameter = rng.uniform(3.5, 5.0)
        ratio = rng.uniform(0.5, 0.9)
        speed = rng.uniform(0.3, 0.7)
        cloud = _bifurcation_cloud(n_points, angle, diameter, ratio, rng)
        local_c = rng.uniform(0.2, 0.8, size=n_points) * (1.0 + 0.5 * mutant[b])
        points[b] = cloud
        compliance[b] = local_c
        inlet[b] = (speed, angle, diameter)
        wss[b] = _wss_field(cloud, local_c, speed)
    return HemoCorpus(
        points=torch.tensor(points, dtype=torch.float32),
        compliance=torch.tensor(compliance, dtype=torch.float32),
        inlet=torch.tensor(inlet, dtype=torch.float32),
        mutant=torch.tensor(mutant, dtype=torch.float32),
        wss=torch.tensor(wss, dtype=torch.float32),
    )
