#!/usr/bin/env bash
set -euo pipefail
# Required environment variables point to existing REAL cached predictions.
: "${R5_MULTI_SEED_ROOT:?Specify 3-seed R3/R4 prediction cache directory}"
: "${R5_PRIMARY_EPISODES:?Specify frozen R3 episodes.csv}"
: "${R5_OUT_ROOT:?Specify NEW empty output directory}"
PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$PROJECT_DIR"
exec python -u scripts/r5_vehicle_aware_benchmark.py \
  --config configs/paper.yaml \
  --r5-settings configs/r5_vehicle.json \
  --multi-seed-root "$R5_MULTI_SEED_ROOT" \
  --primary-episodes "$R5_PRIMARY_EPISODES" \
  --out-root "$R5_OUT_ROOT" \
  --phase all
