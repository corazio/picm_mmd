# Implementation map

Every numbered equation, algorithmic device, reported table, ablation, and metric in the manuscript,
mapped to the file and symbol that carries it. The first-person team voice and all paper provenance
live here; source files carry no comments and no docstrings.

## Total objective and shared latent space

| paper item | location | file | symbol | notes |
|---|---|---|---|---|
| Eq 1 total loss L = L_causal + λ_NS L_physics + λ_ferro L_ferro + λ_sparse \|\|W\|\|_1 + λ_DAG h(W) | §4.1 | `picm_mmd/shell/cask.py` | `PicmMmd.objective` | five-term composite returned as a typed mapping |
| §4.1 inverse-problem formulation (infer G*, δ, ferro pathways) | §4.1.1 | `picm_mmd/shell/raising.py` | `SharedLatent` | bidirectional coupling wiring |
| §4.5 RNF213 embedding -> δ = σ(W_δ h_RNF213) | §4.5 L1135-1138 | `picm_mmd/shell/raising.py` | `SharedLatent.compliance_perturbation` | linear projection R^256 -> R^1 |
| §4.5 WSS -> mechanotransduction activation feature a_mech appended to ferro node features | §4.5 L1138-1142 | `picm_mmd/shell/raising.py` | `SharedLatent.activation_feature` | feeds FerroImmuneGraph |
| §4.5 three-phase coupling γ = (t-100)/200 | §4.5 L1148-1150 | `picm_mmd/setting_up/schedule.py` | `coupling_gamma` | clipped to [0,1] |

## Module A — CausalMechNet (`picm_mmd/jointing/`)

| paper item | location | file | symbol | notes |
|---|---|---|---|---|
| Eq 2 prior soft mask ŵ_ij = w_ij (α + (1-α) M_ij), α=0.3 | §4.2 L1037-1042 | `jointing/croze.py` | `apply_prior_mask` | STRING mask M, keeps non-prior edges discoverable |
| Eq 3 differentiable scoring w_ij = σ(v^T ReLU(U[h_i;h_j]+b)) | §4.2 L1043-1050 | `jointing/bevel.py` | `ScoringNet` | non-linear edge score from node-embedding pairs |
| 4-layer GraphSAGE-style encoder, hidden 256, residual + layer norm, 15/10 neighbor sampling | §4.9 L1331-1335 | `jointing/lattice.py` | `LatticeEncoder` | mean aggregation; optional fan-out subsampling |
| Eq 4 layer mask w_ij = 0 if layer(j) < layer(i) | §4.2 L1051-1056 | `jointing/seam.py` | `layer_mask` | genetic -> mechano -> ferro ordering |
| Eq 5 structural equation x_j = g_ψ(Σ ŵ_ij x_i) + ε, g_ψ = 2-layer MLP + GELU | §4.2 L1058-1061 | `jointing/seam.py` | `StructuralEquation` | per-node reconstruction |
| Eq 6 causal NLL L_causal | §4.2 L1062 | `jointing/seam.py` | `causal_nll` | Gaussian negative log-likelihood |
| §2.1 Table 1 causal metrics; three RNF213 axes (PECAM1/VE-cadherin 0.92, Piezo1/eNOS 0.78, integrin-β1/FAK 0.69) | §2.1 | `proving/gauge.py` | `causal_scores` | reported as edge scores |

## Module B — PhysShearNet (`picm_mmd/firing/`)

| paper item | location | file | symbol | notes |
|---|---|---|---|---|
| PointNet encoder 3->64->128->256->256->128->64, symmetric max-pool, local+global concat | §4.9 L1336-1339 | `firing/kiln.py` | `PointNetEncoder` | per-point + pooled global feature |
| 4-layer DeepONet decoder, trunk 128 / branch 128 -> (u, p) | §4.3 L1079-1082, §4.9 | `firing/camber.py` | `DeepONetDecoder` | trunk(query coords), branch(latent), dot-product |
| Eq 7 WSS τ_w = μ(∇u + ∇u^T)·n̂ \|_wall | §4.3 L1077 | `firing/stave.py` | `wall_shear_stress` | wall-normal traction |
| Eq 8 physics loss L_physics = mean \|\|ρ(u·∇)u + ∇p - μ∇²u\|\|² + \|\|∇·u\|\|² | §4.3 L1083-1086 | `firing/steam.py` | `navier_stokes_residual` | autograd first/second derivatives |
| Eq 9 compliance Robin BC u·n̂\|_wall = c_k(p - p_ext), c_k = c0(1 + δ·1[mutant]) | §4.3 L1087-1091 | `firing/stave.py` | `compliance_coefficient` | δ from shared latent; δ=0 wild-type |
| Eq 10 adaptive weight λ_NS^(t) = λ_NS^(0) exp(-β L_data/L_physics), β=0.1 | §4.3 L1101-1104 | `firing/steam.py` | `adaptive_ns_weight` | balances data vs physics |
| mechanotransduction activation a_mech(τ) = σ((τ - τ_thresh)/T); threshold 1.2 Pa WT -> 1.8 Pa mutant | §4.5 L1139-1141, §2.2 L350-360 | `firing/stave.py` | `mechano_activation` | ~50% threshold shift |
| Table 2 WSS metrics R², MAE, local R²_bif, NS residual | §2.2 | `proving/leaktest.py` | `wss_metrics` | reported targets |

## Module C — FerroImmuneGraph (`picm_mmd/hooping/`)

| paper item | location | file | symbol | notes |
|---|---|---|---|---|
| Eq 11 node feature h_i^(0) = [x_i ; a_i^FerrDb ; a_i^ImmPort] | §4.4 L1110-1115 | `hooping/band.py` | `node_features` | expression + two membership vectors |
| Eq 12 relation-aware attention h_i^(l+1) = σ(Σ_r Σ_j α_ij^{r,l} W_r^l h_j^l) | §4.4 L1116-1118 | `hooping/band.py` | `RelationalAttentionLayer` | per-relation weights, 8 heads |
| Eq 13 Gumbel-Softmax mask m_ij = GumbelSoftmax([log π, log(1-π)]; τ), τ: 1.0->0.1 | §4.4 L1119-1123 | `hooping/rivet.py` | `gumbel_edge_mask` | multiplicative on attention weights |
| Eq 14 ferroptosis classification loss L_ferro (BCE) with attentive readout | §4.4 L1124-1125 | `hooping/girth.py` | `ferro_bce`, `AttentiveReadout` | graph-level prediction |
| §2.3 GPX4->ACSL4->NF-κB axis; System Xc-/SLC7A11->GSH->GPX4; HMGB1->PECAM1 (0.67) | §2.3 | `proving/leaktest.py` | classification + per-class F1 | Table 3 / Table 10 |

## Training, evaluation, runtime

| paper item | location | file | symbol | notes |
|---|---|---|---|---|
| §4.5 three-phase trainer (warm-up 100 / coupling 200 / joint), Adam 3e-4->1e-5 cosine, full-batch hemo + bs16 expression | §4.5 | `setting_up/trussing.py`, `setting_up/schedule.py` | `Trainer`, `cosine_lr` | EMA, early stop patience 50 |
| augmented-Lagrangian acyclicity h(W) = tr(exp(W∘W)) - d, ρ init 1.0 x2 each 100 epochs until h<1e-8 | §4.5 L1166-1169 | `setting_up/acyclicity.py` | `dag_penalty`, `LagrangianState` | NOTEARS constraint |
| Table 1 precision / recall / F1 / SHD / SID | §2.1, §4.7 | `proving/gauge.py` | `causal_metrics`, `structural_hamming`, `structural_intervention` | vs curated ground truth |
| multi-scale path recovery (3-node directed paths) | §2.4, §4.7 L1277 | `proving/gauge.py` | `path_recovery` | strict + partial-credit variants |
| Table 2 R²/MAE/local R²_bif/NS-residual | §2.2 | `proving/leaktest.py` | `wss_metrics` | |
| Table 3/Table 10 AUROC, accuracy, per-class F1 | §2.3, §2.10 | `proving/leaktest.py` | `classification_metrics`, `per_class_f1` | |
| §4.7 permutation test (10,000), bootstrap CI, Bonferroni | §2.9, §4.7 | `proving/leaktest.py` | `permutation_test`, `bootstrap_ci` | significance reporting |
| set_seed, atomic checkpoint (tmp + os.replace), logging, devices | R4, §4.5 | `cellar/{seeding,store,journal,devices}.py` | `set_seed`, `save_atomic`, `get_logger`, `pick_device` | seed stored in every checkpoint |
| CLI verbs season/raise/fire/prove/draw | §README §4-5 | `bench/cooper.py`, `bench/settings.py` | `cli` group | typed-settings TOML + env |

## Ablations and sensitivity (configs in `patterns/build/`)

| reported study | paper | config |
|---|---|---|
| CausalMechNet w/o bio-prior (-5.2%), w/o diff scoring (-3.4%), w/o acyclicity (-2.9%) | §2.5, Table 1, Table 5 | `ablation_causal_*.toml` |
| PhysShearNet w/o NS constraint (R² 0.89->0.83), w/o compliance map, w/o adaptive weighting | §2.5, Table 2 | `ablation_phys_*.toml` |
| FerroImmuneGraph w/o FerrDb (-3.7%), w/o ImmPort (-1.9%), w/o causal masking (-3.2%), w/o edge attention (-1.6%) | §2.5 | `ablation_ferro_*.toml` |
| integrated vs sequential vs modular (path recovery 59 / 52 / 44) | §2.4, Table 4 | `ablation_integration_*.toml` |
| λ_NS sensitivity U-shape (0.01->0.1->1.0), GNN depth 4 vs 8, λ_sparse | §2.6, Table 6 | `supplementary_sensitivity_*.toml` |
| robustness: 20% node dropout, 10% Gaussian noise, OOD HRA000065 | §2.8, Table 8 | `supplementary_robustness_*.toml` |
| pulsatile vs steady flow (λ_NS 0.05 vs 0.1) | §2.2, §2.6 | `supplementary_pulsatile.toml` |

## Written provenance preserved here (not in README)

Data availability (manuscript, verbatim intent): all inputs are public reference datasets — GEO
GSE157628 / GSE189993 / GSE141024, GSA-human HRA000065 (OOD), FerrDb V2, ImmPort, GTEx, KEGG, STRING;
geometries via VMTK, CFD via OpenFOAM; derived data released upon publication.

Code availability (manuscript, verbatim intent): the PICM-MMD framework is implemented in PyTorch 2.1
and PyTorch Geometric 2.4; the codebase, trained weights, configuration files, and reproduction
scripts are provided, with the physics-informed components modular for adaptation to other vascular
diseases by changing the governing equations and boundary conditions.
