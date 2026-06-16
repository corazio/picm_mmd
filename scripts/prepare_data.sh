#!/usr/bin/env bash
set -euo pipefail

# Materialise the seeded synthetic corpus that mirrors the public inputs.
# Real matrices (GEO GSE157628/GSE189993/GSE141024, FerrDb V2, ImmPort, GTEx,
# STRING v12.0, KEGG hsa04510/hsa04670) are downloaded from their canonical
# sources and placed under data/ before training on real tissue.

python -m picm_mmd.bench season --config patterns/build/main.toml
