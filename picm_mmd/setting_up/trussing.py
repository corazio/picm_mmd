from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import torch

from picm_mmd.bench.settings import Experiment
from picm_mmd.cellar.journal import get_logger
from picm_mmd.cellar.seeding import set_seed
from picm_mmd.cellar.store import save_atomic
from picm_mmd.setting_up.acyclicity import LagrangianState
from picm_mmd.setting_up.schedule import cosine_lr, coupling_gamma, gumbel_temperature
from picm_mmd.shell.cask import PicmMmd
from picm_mmd.timberyard.stock import Corpus, minibatches


class Ema:
    def __init__(self, model: torch.nn.Module, decay: float) -> None:
        self.decay = decay
        self.shadow = {k: v.detach().clone() for k, v in model.state_dict().items()}

    def update(self, model: torch.nn.Module) -> None:
        for key, value in model.state_dict().items():
            stored = self.shadow[key]
            if value.dtype.is_floating_point:
                stored.mul_(self.decay).add_(value.detach(), alpha=1.0 - self.decay)
            else:
                self.shadow[key] = value.detach().clone()


@dataclass
class History:
    step_loss: list[float] = field(default_factory=list)
    val_loss: list[float] = field(default_factory=list)


def _hemo_subset(
    n_train: int, split: torch.Tensor, size: int, rng: np.random.Generator
) -> torch.Tensor:
    take = min(size, n_train)
    pick = rng.choice(n_train, size=take, replace=False)
    return split[torch.tensor(pick, dtype=torch.long)]


class Trainer:
    def __init__(self, experiment: Experiment, device: torch.device) -> None:
        self.exp = experiment
        self.device = device
        self.logger = get_logger()

    def fit(
        self,
        model: PicmMmd,
        corpus: Corpus,
        max_epochs: int | None = None,
        max_steps: int | None = None,
        checkpoint: str | None = None,
    ) -> History:
        cfg = self.exp.setting
        set_seed(cfg.seed)
        model.to(self.device)
        optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr)
        lagrangian = LagrangianState(rho=cfg.rho_init, rho_max=cfg.rho_max)
        ema = Ema(model, cfg.ema_decay)
        history = History()
        rng = np.random.default_rng(cfg.seed)
        epochs = max_epochs if max_epochs is not None else cfg.total_epochs
        n_samples = corpus.causal.expression.shape[0]
        train_geoms = corpus.hemo_splits.train
        best = float("inf")
        stale = 0
        steps_done = 0
        for epoch in range(epochs):
            gamma = coupling_gamma(epoch, cfg.warmup_epochs, cfg.coupling_epochs)
            temperature = gumbel_temperature(
                epoch, cfg.total_epochs, cfg.gumbel_start, cfg.gumbel_end
            )
            lr = cosine_lr(epoch, cfg.total_epochs, cfg.lr, cfg.min_lr)
            for group in optimizer.param_groups:
                group["lr"] = lr
            model.train()
            last_h = 0.0
            for batch in minibatches(n_samples, cfg.expression_batch, cfg.seed + epoch):
                hemo_index = _hemo_subset(
                    train_geoms.shape[0], train_geoms, cfg.expression_batch, rng
                )
                objective = model(
                    corpus,
                    hemo_index.to(self.device),
                    batch.to(self.device),
                    temperature=temperature,
                    coupling=gamma,
                    lambda_ns=cfg.lambda_ns,
                    beta=cfg.beta_adapt,
                )
                loss = objective.total(
                    cfg.lambda_ferro,
                    cfg.lambda_sparse,
                    cfg.lambda_dag,
                    lagrangian.rho,
                    lagrangian.multiplier,
                )
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
                optimizer.step()
                ema.update(model)
                last_h = float(objective.acyclicity.detach())
                history.step_loss.append(float(loss.detach()))
                steps_done += 1
                if max_steps is not None and steps_done >= max_steps:
                    return history
            lagrangian.ascend(last_h)
            if (epoch + 1) % 100 == 0:
                lagrangian.tighten()
            val = self._validate(model, corpus)
            history.val_loss.append(val)
            if val < best - 1e-6:
                best = val
                stale = 0
                if checkpoint is not None:
                    save_atomic(
                        {
                            "model": model.state_dict(),
                            "ema": ema.shadow,
                            "seed": cfg.seed,
                            "epoch": epoch,
                            "experiment": self.exp.name,
                        },
                        checkpoint,
                    )
            else:
                stale += 1
            if stale >= cfg.patience:
                self.logger.info("early stop at epoch %d", epoch)
                break
        return history

    def _validate(self, model: PicmMmd, corpus: Corpus) -> float:
        cfg = self.exp.setting
        model.eval()
        val_split = corpus.hemo_splits.val
        ferro_index = torch.arange(corpus.ferro.label.shape[0], device=self.device)
        objective = model(
            corpus,
            val_split.to(self.device),
            ferro_index,
            temperature=cfg.gumbel_end,
            coupling=1.0,
            lambda_ns=cfg.lambda_ns,
            beta=cfg.beta_adapt,
        )
        total = objective.total(cfg.lambda_ferro, cfg.lambda_sparse, cfg.lambda_dag, 0.0, 0.0)
        return float(total.detach())
