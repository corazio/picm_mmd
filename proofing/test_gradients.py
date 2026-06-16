from __future__ import annotations

import torch

from picm_mmd.cellar.seeding import set_seed
from picm_mmd.shell.cask import PicmMmd
from picm_mmd.timberyard.stock import Corpus


def test_every_parameter_receives_gradient(model: PicmMmd, corpus: Corpus) -> None:
    set_seed(0)
    objective = model(
        corpus,
        torch.arange(6),
        torch.arange(8),
        temperature=0.5,
        coupling=1.0,
        lambda_ns=0.1,
        beta=0.1,
    )
    loss = objective.total(1.0, 0.01, 1.0, 1.0, 0.0)
    loss.backward()
    missing = [name for name, p in model.named_parameters() if p.grad is None]
    assert missing == []
    for _, p in model.named_parameters():
        assert torch.isfinite(p.grad).all()
