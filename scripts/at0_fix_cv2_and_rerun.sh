#!/usr/bin/env bash
# bd at0 — repair cv2/libGL on the container box, then rerun the checks.
set -uo pipefail
AT0=/workspace/at0
REPO=/workspace/EveryDream2trainer
LOG=$AT0/glm_fix.log

{
  echo "== try apt GL libs"
  if apt-get install -y libgl1 libglib2.0-0 >/dev/null 2>&1; then
    echo APT-OK
  else
    echo "apt failed; swapping opencv-python -> headless"
    /root/.local/bin/uv pip uninstall -p "$REPO/.venv" opencv-python
    /root/.local/bin/uv pip install -p "$REPO/.venv" opencv-python-headless && echo HEADLESS-OK
  fi
  "$REPO/.venv/bin/python" -c 'import cv2; print("cv2-ok", cv2.__version__)'
} >>"$LOG" 2>&1

if grep -q cv2-ok "$LOG"; then
  setsid nohup bash "$REPO/scripts/at0_sana_checks.sh" >>"$AT0/at0_rerun.log" 2>&1 </dev/null &
  echo RECHECK-LAUNCHED
else
  echo CV2-STILL-BROKEN
fi
