#!/usr/bin/env bash
# Example: PROJECT_DIR=/abs/project DATA_ROOT=/data/RADIal/RADIal RUN_DIR=/abs/runs/paper01 bash scripts/restart/run_restart_linux.sh
set -euo pipefail
: "${PROJECT_DIR:?set PROJECT_DIR}" "${DATA_ROOT:?set DATA_ROOT}" "${RUN_DIR:?set RUN_DIR}"
cd "$PROJECT_DIR"
mkdir -p "$RUN_DIR"
while :; do
  # This exact command is idempotent: complete episodes and minibatches are skipped.
  set +e
  python -u deepwave_revision.py --config configs/paper.yaml \
    --data-root "$DATA_ROOT" --run-root "$RUN_DIR" --device "${DEVICE:-cuda}" \
    all --n "${N_EPISODES:-300}" --assumed-speed "${ASSUMED_SPEED:-10}" \
    >> "$RUN_DIR/pipeline.log" 2>&1
  status=$?
  set -e
  if [[ "$status" -eq 0 ]]; then echo "Pipeline completed"; exit 0; fi
  echo "Python exited ($status). Review $RUN_DIR/pipeline.log; retry in 60s" >&2
  sleep 60
done
