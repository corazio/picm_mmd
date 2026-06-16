from __future__ import annotations

import click
import torch

from picm_mmd.bench.settings import load_experiment
from picm_mmd.cellar.devices import pick_device
from picm_mmd.cellar.journal import get_logger
from picm_mmd.cellar.seeding import set_seed
from picm_mmd.cellar.store import load_checkpoint, save_atomic
from picm_mmd.proving.gauge import binarize, causal_metrics, path_recovery
from picm_mmd.proving.leaktest import classification_metrics, wss_metrics
from picm_mmd.setting_up.trussing import Trainer
from picm_mmd.shell.cask import build_model
from picm_mmd.timberyard.stock import prepare

_logger = get_logger()


@click.group()
def cli() -> None:
    pass


@cli.command()
@click.option("--config", default=None, help="path to a TOML pattern")
def season(config: str | None) -> None:
    exp = load_experiment(config)
    corpus = prepare(exp.stock, exp.setting.seed)
    _logger.info(
        "seasoned corpus: expression %s, geometries %s, ferro graph %s",
        tuple(corpus.causal.expression.shape),
        tuple(corpus.hemo.points.shape),
        tuple(corpus.ferro.node_feat.shape),
    )


@cli.command("raise")
@click.option("--config", default=None)
@click.option("--device", default="auto")
def assemble(config: str | None, device: str) -> None:
    exp = load_experiment(config)
    corpus = prepare(exp.stock, exp.setting.seed)
    model = build_model(exp, corpus).to(pick_device(device))
    total = sum(p.numel() for p in model.parameters())
    _logger.info("raised %s with %d parameters", exp.name, total)


@cli.command()
@click.option("--config", default=None)
@click.option("--device", default="auto")
@click.option("--epochs", "-e", type=int, default=None)
@click.option("--steps", type=int, default=None)
@click.option("--checkpoint", default="runs/last.pt")
def fire(
    config: str | None,
    device: str,
    epochs: int | None,
    steps: int | None,
    checkpoint: str,
) -> None:
    exp = load_experiment(config)
    set_seed(exp.setting.seed)
    corpus = prepare(exp.stock, exp.setting.seed)
    model = build_model(exp, corpus)
    trainer = Trainer(exp, pick_device(device))
    history = trainer.fit(model, corpus, max_epochs=epochs, max_steps=steps, checkpoint=checkpoint)
    first = history.step_loss[0] if history.step_loss else float("nan")
    last = history.step_loss[-1] if history.step_loss else float("nan")
    _logger.info("fired %d steps, loss %.4f -> %.4f", len(history.step_loss), first, last)


@cli.command()
@click.option("--config", default=None)
@click.option("--device", default="auto")
@click.option("--checkpoint", default="runs/last.pt")
def prove(config: str | None, device: str, checkpoint: str) -> None:
    exp = load_experiment(config)
    dev = pick_device(device)
    corpus = prepare(exp.stock, exp.setting.seed)
    model = build_model(exp, corpus).to(dev)
    try:
        payload = load_checkpoint(checkpoint, map_location=str(dev))
        model.load_state_dict(payload["model"])
    except FileNotFoundError:
        _logger.info("no checkpoint at %s, proving the freshly raised model", checkpoint)
    ferro_index = torch.arange(corpus.ferro.label.shape[0], device=dev)
    objective = model(
        corpus,
        corpus.hemo_splits.test.to(dev),
        ferro_index,
        temperature=exp.setting.gumbel_end,
        coupling=1.0,
        lambda_ns=exp.setting.lambda_ns,
        beta=exp.setting.beta_adapt,
    )
    edges = binarize(objective.causal_out.adjacency.detach(), 0.1)
    causal = causal_metrics(edges, corpus.causal.truth)
    paths = path_recovery(edges, corpus.causal.truth, corpus.causal.layer)
    wss = wss_metrics(
        objective.phys_out.wss.detach(),
        corpus.hemo.wss[corpus.hemo_splits.test],
        corpus.hemo.points[corpus.hemo_splits.test],
        float(objective.phys_out.physics_loss.detach()),
    )
    ferro = classification_metrics(objective.ferro_out.logits.detach(), corpus.ferro.label)
    _logger.info("causal %s", causal)
    _logger.info("path recovery %s", paths)
    _logger.info("wss %s", wss)
    _logger.info("ferro %s", ferro)


@cli.command()
@click.option("--config", default=None)
@click.option("--device", default="auto")
@click.option("--checkpoint", default="runs/last.pt")
@click.option("--out", default="runs/draw.pt")
def draw(config: str | None, device: str, checkpoint: str, out: str) -> None:
    exp = load_experiment(config)
    dev = pick_device(device)
    corpus = prepare(exp.stock, exp.setting.seed)
    model = build_model(exp, corpus).to(dev)
    try:
        payload = load_checkpoint(checkpoint, map_location=str(dev))
        model.load_state_dict(payload["model"])
    except FileNotFoundError:
        _logger.info("no checkpoint at %s, drawing from the raised model", checkpoint)
    ferro_index = torch.arange(corpus.ferro.label.shape[0], device=dev)
    objective = model(
        corpus,
        corpus.hemo_splits.test.to(dev),
        ferro_index,
        temperature=exp.setting.gumbel_end,
        coupling=1.0,
        lambda_ns=exp.setting.lambda_ns,
        beta=exp.setting.beta_adapt,
    )
    save_atomic(
        {
            "adjacency": objective.causal_out.adjacency.detach().cpu(),
            "wss": objective.phys_out.wss.detach().cpu(),
            "ferro_logits": objective.ferro_out.logits.detach().cpu(),
        },
        out,
    )
    _logger.info("drew predictions to %s", out)


if __name__ == "__main__":
    cli()
