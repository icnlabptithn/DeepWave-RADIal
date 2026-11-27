#!/usr/bin/env bash
# Set the following variables in the systemd unit or shell before invoking.
set -euo pipefail
: "${R6_PROJECT:?set R6_PROJECT to the unpacked source folder}"
: "${R6_SEEDS:?set R6_SEEDS to the multiseed results root}"
: "${R6_PRIMARY:?set R6_PRIMARY to the frozen 300-episode CSV}"
: "${R6_R5_RESULTS:?set R6_R5_RESULTS to the R5 vehicle output directory}"
: "${R6_GT_OUT:?set R6_GT_OUT to an exclusive R6 output directory}"
cd "$R6_PROJECT"
exec "${R6_PYTHON:-python}" -u scripts/r6_gt_vehicle_reference.py \
 --config configs/paper.yaml --r5-settings configs/r5_vehicle.json \
 --multi-seed-root "$R6_SEEDS" --primary-episodes "$R6_PRIMARY" \
 --r5-results "$R6_R5_RESULTS" --out-root "$R6_GT_OUT" --phase all
