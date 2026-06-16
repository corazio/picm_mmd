from __future__ import annotations

import torch

from picm_mmd.cellar.seeding import set_seed
from picm_mmd.firing.camber import PhysShearNet
from picm_mmd.firing.stave import compliance_coefficient


def test_wildtype_compliance_is_background() -> None:
    delta = torch.tensor(0.7)
    mutant = torch.tensor([0.0, 1.0])
    coefficient = compliance_coefficient(2.0, delta, mutant)
    assert float(coefficient[0]) == 2.0
    assert float(coefficient[1]) > 2.0


def test_navier_stokes_residual_decreases() -> None:
    set_seed(0)
    net = PhysShearNet(
        trunk_dim=16,
        viscosity=3.5e-3,
        density=1060.0,
        background_compliance=1e-9,
        tau_threshold=1.2,
        mech_temp=0.2,
    )
    points = torch.randn(3, 24, 3)
    compliance = torch.rand(3, 24)
    mutant = torch.zeros(3)
    delta = torch.tensor(0.0)
    optimizer = torch.optim.Adam(net.parameters(), lr=1e-2)
    first = None
    last = 0.0
    for _ in range(25):
        out = net(points, compliance, mutant, delta)
        optimizer.zero_grad()
        out.physics_loss.backward()
        optimizer.step()
        last = float(out.physics_loss.detach())
        if first is None:
            first = last
    assert first is not None
    assert last < first
