from __future__ import annotations

from pathlib import Path

import pytest

from picm_mmd.bench.settings import Experiment, load_experiment
from picm_mmd.shell.cask import PicmMmd, build_model
from picm_mmd.timberyard.stock import Corpus, prepare

ROOT = Path(__file__).resolve().parents[1]
SMOKE = ROOT / "patterns" / "build" / "_smoke.toml"
MAIN = ROOT / "patterns" / "build" / "main.toml"


@pytest.fixture
def experiment() -> Experiment:
    return load_experiment(str(SMOKE))


@pytest.fixture
def corpus(experiment: Experiment) -> Corpus:
    return prepare(experiment.stock, experiment.setting.seed)


@pytest.fixture
def model(experiment: Experiment, corpus: Corpus) -> PicmMmd:
    return build_model(experiment, corpus)
