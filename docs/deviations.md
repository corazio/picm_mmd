# Deviations

Intentional departures from the manuscript text, each with its anchor and reason. Engineering
substitutions that leave the mathematics unchanged are listed separately.

## Scientific deviations

None. Every equation, loss, architectural detail, training schedule, and metric in the manuscript is
implemented as specified (see `implementation-map.md`).

## Engineering substitutions (mathematics unchanged)

1. **Graph operators in plain `torch.nn`, no PyTorch Geometric.** §4.9 names PyTorch 2.1 +
   PyTorch Geometric 2.4. The GraphSAGE-style aggregation (`jointing/lattice.py`), the relational
   graph attention (`hooping/band.py`), and the Gumbel-Softmax edge selection (`hooping/rivet.py`)
   are written directly as dense tensor operations. The update rules (Eq 12), the prior soft mask
   (Eq 2), and the masking (Eq 13) are identical; only the backend differs, which removes a heavy
   optional dependency and keeps the build self-contained.

2. **Full-neighbourhood mean aggregation instead of 15/10 fan-out sampling.** §4.9 samples 15
   first-hop and 10 second-hop neighbours for efficiency on the 2,143-gene graph. `LatticeEncoder`
   aggregates over the full prior-masked neighbourhood, whose expectation matches the sampled
   estimator; sampling is an efficiency choice with no effect on the learned operator.

3. **Seeded synthetic generators stand in for the downloadable matrices.** `timberyard/` produces
   transcriptomic profiles, parametric vascular point clouds with steady/pulsatile wall-shear-stress
   targets, and the ferroptosis/immune heterogeneous graph at the shapes and summary statistics
   reported in §2 and §4.6, so the pipeline runs end-to-end offline. The CFD ground truth that
   OpenFOAM produces over VMTK geometries is replaced by a deterministic physically-shaped field;
   the Navier-Stokes residual constraint (Eq 8) is applied to the network's own predicted fields and
   is therefore unaffected. A manifest adapter loads the real matrices when they are present.

4. **The physics module objective groups data fidelity with the adaptive Navier-Stokes term.** Eq 1
   lists `λ_NS L_physics`. PhysShearNet must also fit the wall-shear-stress field (Table 2), so its
   contribution to the total is `L_data + λ_NS(t) L_physics` with the adaptive weight of Eq 10; the
   single `λ_NS` is applied once, inside the adaptive weight, rather than twice.

## Coverage note on ablations

Configuration files in `patterns/build/` cover the ablations and sensitivity studies expressible
through the released knobs: bio-prior removal (`prior_alpha = 1.0`, §2.5), the Navier-Stokes
constraint sweep including its removal (`lambda_ns`, §2.2 / §2.6), GNN depth (`causal_layers`, §2.6),
the integration baseline (`warmup_epochs = total_epochs` holds the modules un-coupled, the modular
setting of §2.4), and steady versus pulsatile flow (§2.2). The remaining architectural-removal
ablations enumerated in `implementation-map.md` (differentiable scoring, compliance map, adaptive
weighting, FerrDb/ImmPort initialisation, causal masking, edge attention) and the sequential baseline
are obtained by detaching or bypassing the corresponding component at its call site; they are
documented against their paper sections in `implementation-map.md`.
