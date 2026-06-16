# Project Context — PICM-MMD

    project_name       : picm_mmd                              [HIGH]
    domain             : rare cerebrovascular mechanism modeling —
                         physics-constrained causal discovery +
                         wall-shear-stress inverse problem (Moyamoya / RNF213)   [HIGH]
    framework          : PyTorch 2.x, plain torch.nn (GNN/operators hand-built)  [HIGH]
    venue              : npj Digital Medicine                  [MED-HIGH]
    primary_datasets   : 8 public sources (see §6)             [HIGH]
    compute_target     : 1x NVIDIA A100 80GB; 23.4 GB peak; 4.3 h end-to-end; ~43 GPU-h total  [HIGH]
    hparams_reference  : §4.5 (training protocol) + §4.9 (implementation) + §2.6 (sensitivity)  [HIGH]
    supp_path          : none
    extra_signals      : no proprietary tokenizer; checkpoints on reasonable request;
                         Eqs (1)-(14); 8 figures; Tables 1-10; OOD set HRA000065

    NEEDS_USER_DECISION: 0

The model is PICM-MMD (Physics-Informed Causal Modeling for Moyamoya Disease). It embeds the
Navier-Stokes equations as soft constraints inside a differentiable causal inference framework and
infers, from 60 vascular-tissue transcriptomic profiles plus synthetic hemodynamic simulation, the
multi-scale chain RNF213 mutation -> mechanotransduction dysregulation -> ferroptosis-immune
dysregulation. Three modules share a latent space: CausalMechNet (differentiable causal graph
learning under a STRING biological prior), PhysShearNet (PointNet encoder + DeepONet decoder with a
Navier-Stokes residual soft constraint that predicts wall shear stress and a mutation-dependent
compliance perturbation), and FerroImmuneGraph (relational graph attention with Gumbel-Softmax edge
selection over a ferroptosis/immune/cross-talk heterogeneous graph).

## 1. project_name — `picm_mmd` [HIGH]
Title "Physics-Informed Causal Modeling of Aberrant Hemodynamics" and the Methods name PICM-MMD
(Methods §4, the framework is introduced as PICM-MMD at Introduction L157 and Code-availability L1388).
snake_case package: `picm_mmd`.

## 2. supp_path — none [HIGH]
No supplementary file ships with the manuscript; all figure legends and ten tables are inside the
main PDF (Figure Legends + Tables sections). Sibling files in the parent folders belong to other
manuscripts and were excluded.

## 3. domain [HIGH]
Computational mechanism discovery for a rare cerebrovascular disorder (Moyamoya disease, MMD). The
task is reformulated as a physics-constrained inverse problem (Methods §4.1): given limited
transcriptomic observations and partial hemodynamic data, infer a multi-layer causal graph
(genetic -> mechanotransduction -> ferroptosis-immune), a mutation-dependent compliance perturbation
that alters wall shear stress, and the ferroptosis-immune pathways activated by aberrant
mechanotransduction.

## 4. framework — PyTorch 2.x, plain torch.nn [HIGH]
Implementation details (§4.9 L1331) state PyTorch 2.1 with PyTorch Geometric 2.4 for graph
operations. This release implements every graph operator (GraphSAGE-style aggregation, relational
graph attention, Gumbel-Softmax masking), the DeepONet/PointNet operators, and the augmented-
Lagrangian NOTEARS acyclicity constraint directly in `torch.nn` with no `torch_geometric` dependency.
The mathematics is identical; the substitution is recorded in `docs/deviations.md`.

## 5. venue — npj Digital Medicine [MED-HIGH]
Manuscript prefix and line-numbered single-column layout, structured "Data availability" and "Code
availability" sections, and "npj Digit. Med." self-references in the reference list (e.g. refs to
npj Digital Medicine articles) are consistent with an npj Digital Medicine submission.

## 6. primary_datasets [HIGH]
All inputs are public; every URL below was resolved during configuration.

| name | version / accession | role | license / access | URL |
|---|---|---|---|---|
| GEO GSE157628 | Agilent GPL16699; 20 samples (11 MMD MCA / 6 IA / 3 EPI) | training transcriptome | public (NCBI GEO terms) | https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE157628 |
| GEO GSE189993 | GPL16699; 32 samples (21 MMD MCA + controls) | training transcriptome | public | https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE189993 |
| GEO GSE141024 | GPL16699; 8 samples (4 MMD STA / 4 IA) | training transcriptome | public | https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE141024 |
| GSA-human HRA000065 | MMD peripheral whole-blood RNA-Seq | OOD generalization | controlled (NGDC GSA-human) | https://ngdc.cncb.ac.cn/gsa-human/ |
| FerrDb V2 | 2023 release | ferroptosis driver/suppressor/marker annotations | public | http://www.zhounan.org/ferrdb/current/ |
| ImmPort | 1,793 immune genes / 17 categories | immune pathway annotations | public (ImmPort terms) | https://www.immport.org/ |
| GTEx | v8 artery aorta + coronary | arterial tissue-relevance filter | public | https://gtexportal.org/ |
| STRING | v12.0 (confidence >= 700) | biological prior mask M | CC BY 4.0 | https://string-db.org/ |
| KEGG | hsa04510, hsa04670 | causal ground-truth edges | academic-use | https://www.genome.jp/kegg/ |

Simulation tools: VMTK (http://www.vmtk.org/ ; https://github.com/vmtk/vmtk) for 1,200 parametric
internal-carotid bifurcation geometries; OpenFOAM (https://www.openfoam.com/) for steady and
pulsatile CFD ground-truth WSS. Blood: Newtonian, rho = 1060 kg/m^3, mu = 3.5e-3 Pa·s, inlet peak
velocity 0.3-0.7 m/s, zero-pressure outlet (§4.6).

This release ships deterministic, seeded synthetic generators that reproduce the structure, shapes,
and reported summary statistics of these inputs so the pipeline runs end-to-end offline; a manifest
adapter loads the real matrices when present.

## 7. compute_target [HIGH]
Single NVIDIA A100 80GB (HBM2E) + AMD EPYC 7763, 256 GB RAM, Ubuntu 22.04, CUDA 12.1 (§4.9 L1344).
Peak GPU memory 23.4 GB; fits a 24 GB consumer card (§2.7 L626). End-to-end training 4.3 h
(CausalMechNet 1.7 h, PhysShearNet 1.4 h, FerroImmuneGraph 1.2 h). Total parameters 12.8 M
(5.1 + 4.9 + 2.8 M). Full study including 100 Optuna trials and ablations ~ 43 GPU-hours (§2.7).

## 8. hparams_reference [HIGH]
- Optimizer Adam; lr 3e-4 cosine-decayed to 1e-5; expression batch 16 (random mini-batches over the
  60 samples); hemodynamic data full-batch (1,200 geometries) (§4.5 L1162-1166).
- Three-phase schedule: 100 warm-up epochs (independent losses) -> 200 gradual-coupling epochs with
  gamma = (t - 100) / 200 -> remaining joint-optimization epochs; ~580 epochs to convergence; early
  stopping patience 50 on validation loss (§4.5 L1145-1161, §4.9 L1346).
- Augmented-Lagrangian DAG enforcement: penalty rho initial 1.0, doubled every 100 epochs until
  h(W) < 1e-8 (§4.5 L1166-1169).
- Loss weights / constants: prior soft-mask alpha = 0.3 (Eq 2, §4.2 L1039); adaptive-weight beta = 0.1
  (Eq 10, §4.3 L1103); lambda_NS = 0.1 steady / 0.05 pulsatile (§2.6 L600); Gumbel-Softmax temperature
  annealed 1.0 -> 0.1 (Eq 13, §4.4 L1121).
- Seeds 42 / 123 / 456; 5-fold cross-validation; results are mean +/- std over 3 seeds (x 5 folds
  where applicable) (§4.5 L1170-1174).
- Architecture: CausalMechNet 4-layer GraphSAGE-style encoder, hidden 256, residual + layer norm,
  15 first-hop / 10 second-hop neighbor sampling; structural equation g_psi a 2-layer MLP with GELU.
  PhysShearNet 6-layer PointNet encoder 3->64->128->256->256->128->64 (symmetric max-pool, local +
  global features) and a 4-layer DeepONet decoder, trunk dim 128, branch dim 128. FerroImmuneGraph
  4-layer relational GAT, 8 attention heads, hidden 128, separate parameters for the three relation
  types (ferroptosis / immune / cross-talk) (§4.9 L1331-1343).
- Data scales: p = 2,143 genes after filtering, n = 60 samples; FerroImmuneGraph 1,248 nodes /
  8,943 STRING edges (conf >= 700) pruned to ~2,147 (§2.1 L248, §2.3 L382-388).

## 9. extra_signals [HIGH]
No proprietary tokenizer. Released checkpoints "available upon reasonable request". The manuscript
contains Eqs (1)-(14), eight figures, and ten tables (Tables 1-10). An out-of-distribution
peripheral-blood evaluation uses HRA000065. The written "Data availability" and "Code availability"
sections are preserved only in this repository's documentation, not in the README. No fairness or
ethics section imposes specific implementation demands.
