from __future__ import annotations

from pathlib import Path

from picm_mmd.bench.settings import load_experiment

MAIN = Path(__file__).resolve().parents[1] / "patterns" / "build" / "main.toml"


def test_main_matches_manuscript() -> None:
    exp = load_experiment(str(MAIN))
    assert exp.setting.lr == 3.0e-4
    assert exp.setting.min_lr == 1.0e-5
    assert exp.setting.warmup_epochs == 100
    assert exp.setting.coupling_epochs == 200
    assert exp.setting.total_epochs == 580
    assert exp.setting.expression_batch == 16
    assert exp.setting.patience == 50
    assert exp.setting.gumbel_start == 1.0
    assert exp.setting.gumbel_end == 0.1
    assert exp.setting.rho_init == 1.0
    assert exp.cask.prior_alpha == 0.3
    assert exp.cask.tau_threshold == 1.2
    assert exp.cask.embed_dim == 256
    assert exp.cask.ferro_heads == 8
    assert exp.cask.ferro_layers == 4
    assert exp.stock.n_genes == 2143
    assert exp.stock.n_samples == 60
    assert exp.stock.n_geometries == 1200
    assert exp.stock.ferro_nodes == 1248
