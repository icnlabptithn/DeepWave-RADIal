#!/usr/bin/env bash
# Optional OS startup wrapper. Configure R62_DATA_ROOT and optionally R62_OUTPUT_ROOT.
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
base="${R62_DATA_ROOT:?Set R62_DATA_ROOT to directory containing multiseed/R3_fixed_300_fix1/R5_vehicle_boundary_v1/R6_GT_lattice_v1}"
out="${R62_OUTPUT_ROOT:-${base}/R6_2_full_300_v1}"
cd "$here"
exec python -u scripts/r6_2_full_factorial.py \
  --config configs/paper.yaml --r5-settings configs/r5_vehicle.json \
  --primary-episodes "$base/R3_fixed_300_fix1/episodes.csv" \
  --multi-seed-root "$base/multiseed" \
  --r5-results "$base/R5_vehicle_boundary_v1" \
  --r6-results "$base/R6_GT_lattice_v1" \
  --out-root "$out" --phase all
