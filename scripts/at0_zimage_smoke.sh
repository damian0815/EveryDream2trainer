#!/usr/bin/env bash
# bd at0 — Z-Image-Turbo torchao-int8 smoke test on a fresh box (bd QLORA_VRAM ref).
# Chain: wait for uv sync -> snapshot Z-Image-Turbo -> run qlora_vram_probe.
# All output to /workspace/at0/zimage_smoke.log; safe to re-run after a freeze.
set -uo pipefail
REPO=/workspace/EveryDream2trainer
LOG=/workspace/at0/zimage_smoke.log
PY=$REPO/.venv/bin/python

say() { echo "[$(date +%T)] $*" | tee -a "$LOG"; }

say "waiting for uv sync..."
for i in $(seq 1 160); do
  if grep -q SYNC-OK /workspace/at0/uvsync.log 2>/dev/null; then break; fi
  if grep -q SYNC-FAIL /workspace/at0/uvsync.log 2>/dev/null; then say "uv sync FAILED"; exit 1; fi
  sleep 15
done
grep -q SYNC-OK /workspace/at0/uvsync.log 2>/dev/null || { say "uv sync never completed"; exit 1; }
say "env ready: $($PY -c 'import torch,diffusers,transformers;print(torch.__version__,torch.cuda.is_available(),diffusers.__version__,transformers.__version__)' 2>&1)"

say "downloading Tongyi-MAI/Z-Image-Turbo (24.6GB transformer fp32 + 8GB Qwen3)..."
$PY - <<'EOF' >>"$LOG" 2>&1 || { say "download FAILED"; exit 1; }
from huggingface_hub import snapshot_download
p = snapshot_download("Tongyi-MAI/Z-Image-Turbo")
print("cached at", p)
EOF
say "weights cached."

say "running probe: torchao_int8 backbone + int4 TE, 1024px, r16, 3 steps (expect ~11.6 GiB peak reserved)"
cd "$REPO" && $PY scripts/qlora_vram_probe.py --base zimage \
    --backbone-quantization torchao_int8 --te-quantization int4 \
    --resolution 1024 --rank 16 --steps 3 2>&1 | tee -a "$LOG"
rc=${PIPESTATUS[0]}
say "probe exit=$rc"
[ "$rc" -eq 0 ] && say "ZIMAGE-SMOKE-OK" || say "ZIMAGE-SMOKE-FAIL"
