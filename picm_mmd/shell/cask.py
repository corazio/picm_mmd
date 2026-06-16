from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn

from picm_mmd.bench.settings import CaskSettings, Experiment
from picm_mmd.firing.camber import PhysOutput, PhysShearNet
from picm_mmd.hooping.girth import FerroImmuneGraph, FerroOutput
from picm_mmd.jointing.seam import CausalMechNet, CausalOutput
from picm_mmd.setting_up.acyclicity import dag_penalty
from picm_mmd.shell.raising import SharedLatent
from picm_mmd.timberyard.stock import Corpus


@dataclass
class Objective:
    causal: torch.Tensor
    shear: torch.Tensor
    ferro: torch.Tensor
    sparsity: torch.Tensor
    acyclicity: torch.Tensor
    causal_out: CausalOutput
    phys_out: PhysOutput
    ferro_out: FerroOutput

    def total(
        self,
        lambda_ferro: float,
        lambda_sparse: float,
        lambda_dag: float,
        rho: float,
        multiplier: float,
    ) -> torch.Tensor:
        h = self.acyclicity
        return (
            self.causal
            + self.shear
            + lambda_ferro * self.ferro
            + lambda_sparse * self.sparsity
            + lambda_dag * h
            + multiplier * h
            + 0.5 * rho * h * h
        )


class PicmMmd(nn.Module):
    def __init__(
        self,
        n_samples: int,
        n_genes: int,
        ferro_in_dim: int,
        ferro_nodes: int,
        ferro_relations: int,
        rnf213: int,
        cfg: CaskSettings,
    ) -> None:
        super().__init__()
        self.rnf213 = rnf213
        self.causal = CausalMechNet(
            n_samples=n_samples,
            n_genes=n_genes,
            embed_dim=cfg.embed_dim,
            n_layers=cfg.causal_layers,
            prior_alpha=cfg.prior_alpha,
        )
        self.phys = PhysShearNet(
            trunk_dim=cfg.deeponet_dim,
            viscosity=cfg.viscosity,
            density=cfg.density,
            background_compliance=cfg.background_compliance,
            tau_threshold=cfg.tau_threshold,
            mech_temp=cfg.mech_temp,
        )
        self.ferro = FerroImmuneGraph(
            in_dim=ferro_in_dim + 1,
            hidden=cfg.ferro_hidden,
            heads=cfg.ferro_heads,
            n_layers=cfg.ferro_layers,
            n_relations=ferro_relations,
            n_nodes=ferro_nodes,
        )
        self.shared = SharedLatent(cfg.embed_dim)

    def forward(
        self,
        corpus: Corpus,
        hemo_index: torch.Tensor,
        ferro_index: torch.Tensor,
        temperature: float,
        coupling: float,
        lambda_ns: float,
        beta: float,
    ) -> Objective:
        causal_out = self.causal(
            corpus.causal.expression, corpus.causal.prior_mask, corpus.causal.layer
        )
        delta = self.shared.compliance_perturbation(causal_out.embeddings, self.rnf213)
        delta = delta * coupling
        phys_out = self.phys(
            corpus.hemo.points[hemo_index],
            corpus.hemo.compliance[hemo_index],
            corpus.hemo.mutant[hemo_index],
            delta,
            wss_target=corpus.hemo.wss[hemo_index],
            lambda_ns=lambda_ns,
            beta=beta,
        )
        activation = phys_out.activation.mean() * coupling
        node_feat = self.shared.activation_feature(corpus.ferro.node_feat[ferro_index], activation)
        ferro_out = self.ferro(
            node_feat,
            corpus.ferro.relations,
            temperature=temperature,
            labels=corpus.ferro.label[ferro_index],
        )
        shear = phys_out.data_loss + phys_out.ns_weight * phys_out.physics_loss
        sparsity = causal_out.adjacency.abs().sum()
        acyclicity = dag_penalty(causal_out.adjacency)
        return Objective(
            causal=causal_out.loss,
            shear=shear,
            ferro=ferro_out.loss,
            sparsity=sparsity,
            acyclicity=acyclicity,
            causal_out=causal_out,
            phys_out=phys_out,
            ferro_out=ferro_out,
        )


def build_model(experiment: Experiment, corpus: Corpus) -> PicmMmd:
    return PicmMmd(
        n_samples=corpus.causal.expression.shape[0],
        n_genes=corpus.causal.expression.shape[1],
        ferro_in_dim=corpus.ferro.node_feat.shape[-1],
        ferro_nodes=corpus.ferro.relations.shape[-1],
        ferro_relations=corpus.ferro.relations.shape[0],
        rnf213=corpus.causal.rnf213,
        cfg=experiment.cask,
    )
