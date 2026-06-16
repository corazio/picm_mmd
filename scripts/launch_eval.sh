#!/usr/bin/env bash
set -euo pipefail

python -m picm_mmd.bench prove \
    --config patterns/build/main.toml \
    --checkpoint runs/main.pt
