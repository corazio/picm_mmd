from __future__ import annotations

import torch

from picm_mmd.cellar.seeding import set_seed
from picm_mmd.shell.cask import PicmMmd
from picm_mmd.timberyard.stock import Corpus


def test_overfit_single_batch(model: PicmMmd, corpus: Corpus) -> None:
    set_seed(0)
    hemo_index = torch.arange(6)
    ferro_index = torch.arange(8)
    optimizer = torch.optim.Adam(model.parameters(), lr=5e-3)
    losses = []
    for _ in range(120):
        objective = model(
            corpus,
            hemo_index,
            ferro_index,
            temperature=0.5,
            coupling=1.0,
            lambda_ns=0.1,
            beta=0.1,
        )
        loss = objective.causal + objective.ferro
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        losses.append(float(loss.detach()))
    assert losses[-1] < 0.4 * losses[0]
