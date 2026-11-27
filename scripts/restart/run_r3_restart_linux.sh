#!/usr/bin/env bash
set -Eeuo pipefail
# Configure these three paths once. Invoke using systemd service example below.
PROJECT_DIR="${PROJECT_DIR:-/opt/RADIal_TIV_R3}"
MULTISEED_ROOT="${MULTISEED_ROOT:-/data/RADIal_results/multiseed}"
RESULT_ROOT="${RESULT_ROOT:-/data/RADIal_results/R3_fixed_300}"
cd "$PROJECT_DIR"
mkdir -p "$RESULT_ROOT"
# -u ensures useful error logging if the GPU worker is killed.
exec python -u scripts/r3_rebenchmark.py --config configs/paper.yaml \
  --multi-seed-root "$MULTISEED_ROOT" --out-root "$RESULT_ROOT" \
  --n 300 --selection-seed 2026 --assumed-speed 10
