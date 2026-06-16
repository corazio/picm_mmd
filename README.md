# Conservation treatment report — PICM-MMD

    Object            : PICM-MMD, a physics-informed causal model of aberrant hemodynamics
    Object number     : picm_mmd
    Material          : PyTorch 2.x, plain torch.nn
    Origin            : npj Digital Medicine submission
    Condition         : runs end-to-end on CPU or a single GPU
    Examined by       : the authoring team

This report records the treatment applied to a single object: the code that accompanies our study of
Moyamoya disease. The object joins three worked pieces — a causal gene graph, a physics-constrained
shear-stress field, and a ferroptosis-immune network — into one cask around a shared latent space,
the way a cooper raises staves, bends them over heat, and binds them with iron hoops.

---

## 1. Object identification

The framework embeds the Navier-Stokes equations as soft constraints inside a differentiable causal
inference network and infers, from 60 vascular-tissue transcriptomic profiles and synthetic
hemodynamic simulation, the chain from the RNF213 p.R4810K variant through mechanotransduction to
ferroptosis-immune dysregulation. The package is laid out as a cooper's workshop:

| station | package | role |
|---|---|---|
| timber yard | `picm_mmd/timberyard` | seasons the stock: transcriptome, geometries, pathway tallies |
| jointing | `picm_mmd/jointing` | CausalMechNet: prior soft mask, differentiable scoring, structural equation |
| firing | `picm_mmd/firing` | PhysShearNet: PointNet encoder, DeepONet decoder, Navier-Stokes residual |
| hooping | `picm_mmd/hooping` | FerroImmuneGraph: relational attention, Gumbel-Softmax edge selection |
| shell | `picm_mmd/shell` | shared latent, the assembled cask, the composite objective |
| setting up | `picm_mmd/setting_up` | three-phase trainer, cosine schedule, augmented-Lagrangian acyclicity |
| proving | `picm_mmd/proving` | causal metrics, shear metrics, permutation and bootstrap statistics |
| cellar | `picm_mmd/cellar` | seeding, logging, atomic checkpoints, device selection |
| bench | `picm_mmd/bench` | the cooper's bench: typed settings and the command line |

## 2. Summary of treatment

The three stations train together. CausalMechNet learns a directed gene graph under a STRING prior;
its RNF213 embedding sets a compliance perturbation that PhysShearNet feeds into a Robin boundary
condition; PhysShearNet predicts wall shear stress whose mechanotransduction activation becomes a
node feature for FerroImmuneGraph. Training proceeds in three phases — independent warm-up, gradual
coupling, then joint optimisation — with the Navier-Stokes residual acting as the inductive bias that
keeps the small-sample fit physically consistent.

## 3. Materials and equipment

```bash
pip install -e .            # from a clone
pip install -e ".[dev]"     # with ruff, black, isort, mypy, pytest
```

```bash
conda env create -f environment.yml
conda activate picm-mmd
```

```bash
docker build -t picm_mmd:latest .
docker run --rm picm_mmd:latest --help
```

## 4. Condition before treatment

All inputs are public; every link was resolved before treatment began. The repository ships seeded
synthetic stock that matches the shapes and reported statistics so the object runs offline; a
manifest adapter loads the real matrices when they are present under `data/`.

| source | accession / version | role | link |
|---|---|---|---|
| GEO GSE157628 | 20 samples, MCA | training transcriptome | https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE157628 |
| GEO GSE189993 | 32 samples, MCA | training transcriptome | https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE189993 |
| GEO GSE141024 | 8 samples, STA | training transcriptome | https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE141024 |
| GSA-human HRA000065 | peripheral whole blood | out-of-distribution check | https://ngdc.cncb.ac.cn/gsa-human/ |
| FerrDb V2 | 2023 | ferroptosis annotations | http://www.zhounan.org/ferrdb/current/ |
| ImmPort | 1,793 genes | immune annotations | https://www.immport.org/ |
| GTEx | artery tissues | tissue-relevance filter | https://gtexportal.org/ |
| STRING | v12.0, conf >= 700 | biological prior mask | https://string-db.org/ |
| KEGG | hsa04510, hsa04670 | causal ground truth | https://www.genome.jp/kegg/ |

Geometries are built with VMTK (http://www.vmtk.org/) and the CFD ground truth with OpenFOAM
(https://www.openfoam.com/): 1,200 parametric internal-carotid bifurcations, Newtonian blood
(rho = 1060 kg/m^3, mu = 3.5e-3 Pa*s).

## 5. Treatment carried out

```bash
python -m picm_mmd.bench season --config patterns/build/main.toml    # season the stock
python -m picm_mmd.bench raise  --config patterns/build/main.toml    # raise the cask, report size
python -m picm_mmd.bench fire   --config patterns/build/main.toml --checkpoint runs/main.pt
python -m picm_mmd.bench prove  --config patterns/build/main.toml --checkpoint runs/main.pt
python -m picm_mmd.bench draw   --config patterns/build/main.toml --checkpoint runs/main.pt --out runs/draw.pt
```

Ablations and sensitivity studies select a pattern from `patterns/build/`, for example
`--config patterns/build/ablation_phys_no_ns.toml` or `--config patterns/build/supplementary_pulsatile.toml`.

## 6. Examination findings

Values are the manuscript's reported figures with their tolerances; `prove` prints the matching
quantities.

| finding | command | expected |
|---|---|---|
| causal F1 against curated ground truth | `prove` | 0.77 +/- 0.03 |
| structural Hamming distance | `prove` | 97 +/- 12 |
| structural intervention distance | `prove` | 168 +/- 21 |
| multi-scale path recovery (integrated) | `prove` | 0.59 |
| wall shear stress R^2 | `prove` | 0.89 +/- 0.02 |
| wall shear stress MAE | `prove` | 2.3e-4 Pa |
| local R^2 at the bifurcation | `prove` | 0.82 +/- 0.03 |
| Navier-Stokes residual norm | `prove` | 8.7e-4 |
| ferroptosis-immune AUROC | `prove` | 0.91 +/- 0.03 |
| ferroptosis-immune accuracy | `prove` | 0.87 +/- 0.04 |
| mechanotransduction threshold, wild-type to mutant | `draw` | 1.2 Pa to 1.8 Pa |

## 7. Environmental requirements

| item | value |
|---|---|
| accelerator | 1x NVIDIA A100 80GB (HBM2E) |
| peak memory | 23.4 GB (fits a 24 GB card) |
| end-to-end training | 4.3 h (1.7 + 1.4 + 1.2 h across the three stations) |
| parameters | 12.8 M (5.1 + 4.9 + 2.8 M) |
| full study | ~43 GPU-hours including 100 Optuna trials and ablations |
| host | AMD EPYC 7763, 256 GB RAM, Ubuntu 22.04, CUDA 12.1 |

## 8. Recommendations for care and handling

- The synthetic stock reproduces the structure and reported statistics of the inputs; for the real
  tissue findings, place the public matrices under `data/` and re-run from `season`.
- The acyclicity constraint encodes a directed-acyclic assumption; the HMGB1 to PECAM1 feedback that
  the study reports is therefore represented as a single directed edge.
- The study is computational and uses only public, anonymised reference datasets; the causal graphs
  are hypothesis-generating and require experimental validation before clinical interpretation.
- Released weights are available upon reasonable request.

The complete treatment record, the equation-to-file map, and the recorded engineering substitutions
are held in `docs/`.
