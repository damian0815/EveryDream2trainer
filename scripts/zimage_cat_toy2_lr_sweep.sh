#!/usr/bin/env bash
# bd lvs: sequential LR sweep for zimage-cat-toy2-sweep.json (one GPU).
# Each LR is the same config with --lr and --logdir overridden on the CLI.
# Per-run logs go to ${LOG_DIR}/sweep_lr<LR>.log, a one-line-per-run summary
# to ${MASTER}; rc=0 means the run reached epoch 100.
# Usage on the box:  nohup bash scripts/zimage_cat_toy2_lr_sweep.sh >/dev/null 2>&1 &
set -u
cd "$(dirname "$0")/.." || exit 1
PY="${PY:-.venv/bin/python}"
LOG_DIR="${LOG_DIR:-/workspace/at0}"
MASTER="${MASTER_LOG:-${LOG_DIR}/sweep_master.log}"
for LR in 1e-4 3e-4 1e-3; do
  LOG="${LOG_DIR}/sweep_lr${LR}.log"
  echo "=== lr=${LR} start $(date -Is)" >> "$MASTER"
  "$PY" train_diffusers.py --config zimage-cat-toy2-sweep.json \
      --lr "$LR" --logdir "logs/zimage-8bit-cat-toy2-lr${LR}" > "$LOG" 2>&1
  RC=$?
  echo "=== lr=${LR} end rc=${RC} $(date -Is)" >> "$MASTER"
  if [ "$RC" -ne 0 ] && [ "${STOP_ON_FAIL:-0}" = "1" ]; then
    echo "=== sweep aborted at lr=${LR} $(date -Is)" >> "$MASTER"
    break
  fi
done
echo "=== sweep done $(date -Is)" >> "$MASTER"
