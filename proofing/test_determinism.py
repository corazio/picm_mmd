from __future__ import annotations

import torch

from picm_mmd.bench.settings import Experiment
from picm_mmd.cellar.seeding import set_seed
from picm_mmd.shell.cask import build_model
from picm_mmd.timberyard.stock import prepare


def _single_loss(experiment: Experiment) -> float:
    set_seed(experiment.setting.seed)
    corpus = prepare(experiment.stock, experiment.setting.seed)
    model = build_model(experiment, corpus)
    objective = model(
        corpus,
        torch.arange(6),
        torch.arange(8),
        temperature=0.5,
        coupling=0.0,
        lambda_ns=0.1,
        beta=0.1,
    )
    return float(objective.causal.detach())


def test_same_seed_same_loss(experiment: Experiment) -> None:
    first = _single_loss(experiment)
    second = _single_loss(experiment)
    assert first == second


def test_loss_is_finite(experiment: Experiment) -> None:
    value = _single_loss(experiment)
    assert value == value
    assert abs(value) < 1e6
