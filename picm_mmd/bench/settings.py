from __future__ import annotations

import typed_settings as ts


@ts.settings(frozen=True)
class StockSettings:
    n_samples: int = 60
    n_genes: int = 2143
    n_mechano: int = 64
    n_ferro: int = 96
    edge_density: float = 0.015
    prior_recall: float = 0.8
    prior_noise: float = 0.02
    n_geometries: int = 1200
    n_points: int = 256
    mutant_fraction: float = 0.5
    ferro_nodes: int = 1248
    ferro_relations: int = 3
    ferro_signal: int = 48


@ts.settings(frozen=True)
class CaskSettings:
    embed_dim: int = 256
    causal_layers: int = 4
    fanout_first: int = 15
    fanout_second: int = 10
    point_latent: int = 64
    deeponet_dim: int = 128
    ferro_hidden: int = 128
    ferro_heads: int = 8
    ferro_layers: int = 4
    prior_alpha: float = 0.3
    viscosity: float = 3.5e-3
    density: float = 1060.0
    background_compliance: float = 1.0e-9
    tau_threshold: float = 1.2
    mech_temp: float = 0.2


@ts.settings(frozen=True)
class SettingSettings:
    lr: float = 3.0e-4
    min_lr: float = 1.0e-5
    warmup_epochs: int = 100
    coupling_epochs: int = 200
    total_epochs: int = 580
    expression_batch: int = 16
    patience: int = 50
    lambda_ns: float = 0.1
    lambda_ferro: float = 1.0
    lambda_sparse: float = 0.01
    lambda_dag: float = 1.0
    beta_adapt: float = 0.1
    gumbel_start: float = 1.0
    gumbel_end: float = 0.1
    rho_init: float = 1.0
    rho_max: float = 1.0e8
    ema_decay: float = 0.999
    grad_clip: float = 1.0
    flow: str = "steady"
    seed: int = 42


@ts.settings(frozen=True)
class Experiment:
    name: str = "main"
    stock: StockSettings = StockSettings()
    cask: CaskSettings = CaskSettings()
    setting: SettingSettings = SettingSettings()


def load_experiment(config: str | None) -> Experiment:
    loaders: list[ts.FileLoader | ts.EnvLoader] = []
    if config:
        loaders.append(ts.FileLoader(formats={"*.toml": ts.TomlFormat(None)}, files=[config]))
    loaders.append(ts.EnvLoader(prefix="PICM_MMD_"))
    return ts.load_settings(Experiment, loaders=loaders)
