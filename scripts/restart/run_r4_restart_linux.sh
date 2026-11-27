#!/usr/bin/env bash
set -euo pipefail
# EDIT paths before installing as systemd service. Do not auto-delete protocols.
cd /PATH/TO/DeepWave-RADIal
exec python -u scripts/r4_vehicle_hard_benchmark.py \
 --config configs/paper.yaml \
 --multi-seed-root /REPLACE_WITH_OLD_RESULTS/multiseed \
 --primary-episodes /REPLACE_WITH_R3_RESULTS/R3_fixed_300_fix1/episodes.csv \
 --hard-settings configs/r4_hard.json \
 --out-root /REPLACE_WITH_NEW_RESULTS/R4_exact_hard_v1 \
 --assumed-speed 10 --tracking-speed 3 --trace-first 2 --phase all
