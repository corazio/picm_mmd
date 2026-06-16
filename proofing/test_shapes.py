from __future__ import annotations

import torch

from picm_mmd.shell.cask import PicmMmd
from picm_mmd.timberyard.stock import Corpus


def test_corpus_shapes(corpus: Corpus) -> None:
    assert corpus.causal.expression.shape == (24, 40)
    assert corpus.causal.prior_mask.shape == (40, 40)
    assert corpus.hemo.points.shape == (24, 48, 3)
    assert corpus.ferro.relations.shape == (3, 40, 40)


def test_forward_shapes(model: PicmMmd, corpus: Corpus) -> None:
    hemo_index = torch.arange(6)
    ferro_index = torch.arange(8)
    objective = model(
        corpus,
        hemo_index,
        ferro_index,
        temperature=0.5,
        coupling=1.0,
        lambda_ns=0.1,
        beta=0.1,
    )
    assert objective.causal_out.adjacency.shape == (40, 40)
    assert objective.phys_out.wss.shape == (6, 48)
    assert objective.phys_out.velocity.shape == (6, 48, 3)
    assert objective.ferro_out.logits.shape == (8,)
    for term in (objective.causal, objective.shear, objective.ferro, objective.acyclicity):
        assert term.ndim == 0


def test_adjacency_respects_layers(model: PicmMmd, corpus: Corpus) -> None:
    objective = model(
        corpus,
        torch.arange(4),
        torch.arange(8),
        temperature=0.5,
        coupling=0.0,
        lambda_ns=0.1,
        beta=0.1,
    )
    adjacency = objective.causal_out.adjacency.detach()
    layer = corpus.causal.layer
    forbidden = (layer.unsqueeze(1) > layer.unsqueeze(0)).float()
    assert float((adjacency * forbidden).abs().sum()) == 0.0
