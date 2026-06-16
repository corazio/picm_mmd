# Repository plan

## Layout

    picm_mmd/
      __init__.py
      timberyard/            data: select and season the stock
        seasoning.py         transcriptomic QC + ComBat-style adjust + variance filter (2143 x 60)
        billets.py           1200 parametric vascular point clouds + steady/pulsatile WSS targets
        tallies.py           STRING prior mask, KEGG ground truth, FerrDb/ImmPort/GTEx annotations, gene layers
        stock.py             batching, splits, the assembled corpus passed between stations
      jointing/             CausalMechNet: fit the stave edges
        croze.py             Eq 2 biological prior soft mask
        bevel.py             Eq 3 differentiable scoring network
        lattice.py           GraphSAGE-style node-embedding encoder
        seam.py              Eq 4 layer mask, Eq 5 structural equation, Eq 6 causal NLL
      firing/               PhysShearNet: bend the staves under physics
        kiln.py              PointNet encoder
        camber.py            DeepONet decoder -> (u, p)
        steam.py             Eq 8 Navier-Stokes residual, Eq 10 adaptive weight
        stave.py             Eq 7 WSS, Eq 9 compliance Robin BC, mechano-activation
      hooping/              FerroImmuneGraph: bind with iron hoops
        band.py              Eq 11 node features, Eq 12 relational attention
        rivet.py             Eq 13 Gumbel-Softmax edge mask + temperature anneal
        girth.py             Eq 14 attentive readout + ferroptosis classification loss
      shell/                shared latent + assembled cask
        raising.py           shared latent, RNF213 -> delta, WSS -> activation feature
        cask.py              PicmMmd model, Eq 1 total objective
      setting_up/           training
        schedule.py          three-phase coupling gamma, cosine LR
        acyclicity.py        augmented-Lagrangian NOTEARS h(W)
        trussing.py          Trainer (Adam, EMA, atomic checkpoints, early stop)
      proving/              evaluation
        gauge.py             causal P/R/F1, SHD, SID, path recovery
        leaktest.py          WSS metrics, classification metrics, permutation + bootstrap
      cellar/               runtime
        seeding.py           set_seed
        journal.py           logging
        store.py             atomic checkpoint io
        devices.py           device selection
      bench/                CLI
        settings.py          typed-settings frozen settings + loaders
        cooper.py            click command group (season/raise/fire/prove/draw)
        __main__.py          python -m picm_mmd.bench
    patterns/               configuration (TOML)
      cask/ stock/ setting/  component defaults
      build/                 main.toml, ablation_*.toml, supplementary_*.toml, _smoke.toml
    proofing/               pytest suite (testpaths)
    scripts/                launch_train.sh, launch_eval.sh, prepare_data.sh
    docs/                   project-context.md, implementation-map.md, deviations.md
    assets/

## Module responsibilities

- `timberyard` owns every input modality and ships seeded synthetic generators that match the
  reported shapes and statistics; it is the only station that touches files.
- `jointing`, `firing`, `hooping` are independent craft stations, each a self-contained `nn.Module`
  exposing a forward pass and its own loss term.
- `shell` raises the three stations onto a shared latent and computes the composite objective.
- `setting_up` drives the three-phase optimisation and the acyclicity constraint.
- `proving` is read-only: metrics and statistics, no training state.
- `cellar` and `bench` are infrastructure; only `bench` and `timberyard` perform I/O.

## Pinned dependencies

- python >= 3.11
- torch == 2.* (developed on 2.x CPU/CUDA)
- numpy, scipy, scikit-learn
- typed-settings >= 24 (TOML + env), attrs, click
- dev: ruff, black, isort, mypy, pytest, pre-commit

## Test coverage plan (`proofing/`, varied kinds)

- shape: encoder/decoder/graph output shapes
- physics invariant: divergence-free residual decreases under optimisation; WT compliance delta == 0
- overfit single batch: causal + ferro losses collapse on one repeated batch
- metric correctness: SHD / AUROC / bootstrap CI against hand-computed references
- gradient flow: every module parameter receives a finite gradient through the composite loss
- regression: deterministic golden values under a fixed seed
- config integrity: main pattern equals the manuscript hyper-parameters
- style guard: ast + tokenize scan for comments / docstrings / forbidden phrases / emoji
- end-to-end smoke: two training steps on `_smoke.toml`, loss decreases
