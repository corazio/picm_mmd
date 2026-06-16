#!/usr/bin/env bash
set -euo pipefail

# Single A100 run reproducing the primary result.
python -m picm_mmd.bench fire \
    --config patterns/build/main.toml \
    --device auto \
    --checkpoint runs/main.pt

# Multi-GPU example (torchrun); the model fits on one 80GB A100 at 23.4GB peak.
# torchrun --standalone --nproc_per_node=1 -m picm_mmd.bench fire \
#     --config patterns/build/main.toml --checkpoint runs/main.pt
