#!/usr/bin/env bash
# bd EveryDream2trainer-fmd: sequential LR sweep for
# sana15-diffusers-cat-toy2-sweep.json (one GPU).
#
# Three INDEPENDENT 100-epoch rank-16 LoRA runs over examples/cat-toy2 at
# lr 1e-4, 3e-4 and 1e-3. Only --lr and --logdir differ (CLI beats JSON), and
# each run starts fresh from the diffusers base: no --resume_from / --lora_resume
# here, and never chain one LR from another.
#
# Unlike scripts/zimage_cat_toy2_lr_sweep.sh, this sweep STOPS on the first
# failed run and exits with that run's status. A crashed run produces no
# comparable artifacts, so continuing would only add runs from a machine state
# we can no longer trust; fix the cause and restart just the affected LR.
#
# Console logs live OUTSIDE the repository (runtime dir; the GPU box is
# ephemeral and logs must be pulled, not rebuilt). Nothing here is host- or
# checkout-specific — pass everything through the environment:
#   PY              python interpreter   (default .venv/bin/python)
#   CONFIG          training config      (default sana15-diffusers-cat-toy2-sweep.json)
#   LRS             LR list              (default "1e-4 3e-4 1e-3"; set to re-run one LR)
#   LOGDIR_PREFIX   per-LR logdir stem   (default logs/sana15-diffusers-cat-toy2-lr;
#                   set for a variant sweep so its runs never share a logdir with
#                   another, e.g. logs/sana15-diffusers-cat-toy2-b4-lr)
#   LOG_DIR         runtime log dir      (default $HOME/ed-sweep-logs/<sweep>)
#   MASTER_LOG master log file      (default $LOG_DIR/sweep_master.log)
#
# Launch (survives an ssh drop):
#   nohup setsid bash scripts/sana15_diffusers_cat_toy2_lr_sweep.sh >/dev/null 2>&1 &
#   tail -F "${LOG_DIR:-$HOME/ed-sweep-logs/sana15-diffusers-cat-toy2-lr-sweep}/sweep_master.log"
#
# Preflight first (NOT one of the three scored runs — delete its logdir after):
#   .venv/bin/python train_diffusers.py \
#       --config sana15-diffusers-cat-toy2-sweep.json \
#       --logdir logs/sana15-diffusers-preflight --max_steps 2 2>&1 | tee /dev/null
# Require exit 0, exactly three non-empty pretrain JPGs, no "caught exception",
# no traceback, a rank-16 LoRA save, and NO sana_y_embedding.safetensors.
#
# Per-run artifacts land in the nested timestamped project logdir under
# --logdir, not at the top level: check the 33 JPGs, ten rank-16 LoRA saves and
# the resolved "<project>-<time>_main.json" on disk rather than trusting rc.
set -u
cd "$(dirname "$0")/.." || exit 1

PY="${PY:-.venv/bin/python}"
CONFIG="${CONFIG:-sana15-diffusers-cat-toy2-sweep.json}"
# LRS exists so an aborted run can be re-run alone without re-running the
# completed ones; the default is the bead's full sweep.
LRS="${LRS:-1e-4 3e-4 1e-3}"
# Keeps variant sweeps (batch-4, different epoch counts) out of the batch-1
# logdirs so artifact counts can never be mixed between experiments.
LOGDIR_PREFIX="${LOGDIR_PREFIX:-logs/sana15-diffusers-cat-toy2-lr}"
LOG_DIR="${LOG_DIR:-${HOME:-/tmp}/ed-sweep-logs/sana15-diffusers-cat-toy2-lr-sweep}"
mkdir -p "$LOG_DIR" || exit 1
MASTER="${MASTER_LOG:-${LOG_DIR}/sweep_master.log}"

echo "=== sweep start pid=$$ config=${CONFIG} lrs=[ ${LRS} ] prefix=${LOGDIR_PREFIX} $(date -u +%Y-%m-%dT%H:%M:%SZ)" >> "$MASTER"
for LR in ${LRS}; do
  LOG="${LOG_DIR}/sweep_lr${LR}.log"
  RUN_LOGDIR="${LOGDIR_PREFIX}${LR}"
  echo "=== lr=${LR} start log=${LOG} logdir=${RUN_LOGDIR} $(date -u +%Y-%m-%dT%H:%M:%SZ)" >> "$MASTER"
  "$PY" train_diffusers.py --config "$CONFIG" \
      --lr "$LR" --logdir "$RUN_LOGDIR" > "$LOG" 2>&1
  RC=$?
  echo "=== lr=${LR} end rc=${RC} $(date -u +%Y-%m-%dT%H:%M:%SZ)" >> "$MASTER"
  if [ "$RC" -ne 0 ]; then
    echo "=== sweep aborted at lr=${LR} rc=${RC}, remaining LRs not run $(date -u +%Y-%m-%dT%H:%M:%SZ)" >> "$MASTER"
    exit "$RC"
  fi
done
echo "=== sweep done $(date -u +%Y-%m-%dT%H:%M:%SZ)" >> "$MASTER"
