from __future__ import annotations

from pathlib import Path

import torch

from picm_mmd.bench.settings import Experiment
from picm_mmd.cellar.devices import pick_device
from picm_mmd.setting_up.trussing import Trainer
from picm_mmd.shell.cask import PicmMmd
from picm_mmd.timberyard.stock import Corpus


def test_smoke_loss_decreases(
    experiment: Experiment, corpus: Corpus, model: PicmMmd, tmp_path: Path
) -> None:
    trainer = Trainer(experiment, pick_device("cpu"))
    checkpoint = str(tmp_path / "smoke.pt")
    history = trainer.fit(model, corpus, max_steps=8, checkpoint=checkpoint)
    assert len(history.step_loss) == 8
    assert history.step_loss[-1] < history.step_loss[0]


def test_checkpoint_carries_seed(
    experiment: Experiment, corpus: Corpus, model: PicmMmd, tmp_path: Path
) -> None:
    trainer = Trainer(experiment, pick_device("cpu"))
    checkpoint = tmp_path / "kept.pt"
    trainer.fit(model, corpus, max_epochs=2, checkpoint=str(checkpoint))
    assert checkpoint.exists()
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    assert payload["seed"] == experiment.setting.seed
    assert "model" in payload
