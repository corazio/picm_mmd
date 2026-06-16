from __future__ import annotations

import torch

from picm_mmd.hooping.rivet import EdgeMasker, gumbel_softmax_binary
from picm_mmd.setting_up.acyclicity import dag_penalty
from picm_mmd.setting_up.schedule import cosine_lr, coupling_gamma, gumbel_temperature


def test_acyclicity_is_zero_for_dag() -> None:
    chain = torch.zeros(4, 4)
    chain[0, 1] = chain[1, 2] = chain[2, 3] = 0.9
    assert float(dag_penalty(chain)) < 1e-4


def test_acyclicity_positive_for_cycle() -> None:
    cycle = torch.zeros(3, 3)
    cycle[0, 1] = cycle[1, 2] = cycle[2, 0] = 0.9
    assert float(dag_penalty(cycle)) > 1e-3


def test_gumbel_hard_is_binary() -> None:
    torch.manual_seed(0)
    probability = torch.rand(20, 20)
    hard = gumbel_softmax_binary(probability, temperature=0.5, hard=True)
    unique = set(hard.reshape(-1).tolist())
    assert unique.issubset({0.0, 1.0})


def test_edge_mask_restricted_to_adjacency() -> None:
    torch.manual_seed(0)
    masker = EdgeMasker(8)
    adjacency = torch.zeros(8, 8)
    adjacency[0, 1] = adjacency[2, 3] = 1.0
    mask = masker(adjacency, temperature=0.5, hard=True).detach()
    assert float((mask * (1.0 - adjacency)).sum()) == 0.0


def test_schedule_phases() -> None:
    assert coupling_gamma(50, 100, 200) == 0.0
    assert coupling_gamma(200, 100, 200) == 0.5
    assert coupling_gamma(400, 100, 200) == 1.0
    assert gumbel_temperature(0, 580, 1.0, 0.1) == 1.0
    assert abs(cosine_lr(0, 580, 3e-4, 1e-5) - 3e-4) < 1e-9
    assert abs(cosine_lr(579, 580, 3e-4, 1e-5) - 1e-5) < 1e-9
