#!/usr/bin/env bash
# bd at0 — SANA parity checks 2-4 on the post-refactor loader (working HEAD).
# Check 1 (bit-parity golden vs d1a3c92) already PASSED 2026-12-10 (see bead).
# Detached-safe: log to /workspace/at0/sana_checks.log; each check prints
# CHECK-N-OK / CHECK-N-FAIL. Do not abort on first failure — all are recorded.
set -uo pipefail
REPO=/workspace/EveryDream2trainer
AT0=/workspace/at0
LOG=$AT0/sana_checks.log
PY=$REPO/.venv/bin/python
VIDEO=Efficient-Large-Model/SANA-Video_2B_480p_diffusers
GEMMA=Efficient-Large-Model/gemma-2-2b-it
IMG=Efficient-Large-Model/SANA1.5_1.6B_1024px_diffusers
VDATA=$AT0/vdata
IDATA=$AT0/idata
cd "$REPO"

say() { echo "[$(date +%T)] $*" | tee -a "$LOG"; }

say "=== pre: env check + synthetic data + weight snapshots ==="
$PY -c "import torch,diffusers,transformers,av,tensorboard,pynvml,ftfy;print('env ok', torch.__version__, torch.cuda.is_available())" 2>&1 | tee -a "$LOG" \
  || { say "ENV-FAIL"; exit 1; }
$PY scripts/at0_synth_data.py --video-out "$VDATA" --image-out "$IDATA" 2>&1 | tee -a "$LOG" \
  || { say "SYNTH-FAIL"; exit 1; }
$PY - <<EOF 2>&1 | tee -a "$LOG" || { say "DOWNLOAD-FAIL"; exit 1; }
from huggingface_hub import snapshot_download
for repo in ["$VIDEO", "$GEMMA", "$IMG"]:
    print("cached:", snapshot_download(repo))
EOF

# ---------------------------------------------------------------- CHECK 2 --
say "=== CHECK 2: int4 TE + true fp32 video VAE (g12.7 contract) ==="
$PY train_sana.py --config train_sana_video.json --is_video \
    --model_id "$VIDEO" --data_root "$VDATA" --logdir logs/at0_int4 \
    --max_steps 1 --seed 0 --param_drift_every 0 \
    --te_quantization int4 --sana_video_vae_dtype fp32 \
    --sample_prompts '' --validation_config None \
    --debug_dump_dir dumps/at0_int4 >>"$LOG" 2>&1
if [ $? -eq 0 ] \
   && grep -q "VAE re-loaded in float32" "$LOG" \
   && ! grep -q "fp32 VAE skipped" "$LOG" \
   && ! grep -qE "DeviceMover|dispatched.*cannot.*to\(\)" "$LOG"; then
  say "CHECK-2-OK"; else say "CHECK-2-FAIL"; fi

# ---------------------------------------------------------------- CHECK 3 --
say "=== CHECK 3: sana-image LoRA producer/resume/consumer round-trip ==="
$PY train_sana.py --config train_flow_matching.json \
    --model_id "$IMG" --data_root "$IDATA" --logdir logs/at0_lora \
    --max_steps 1 --seed 0 --lora --save_every 1 --batch_size 2 \
    --sample_prompts '' --validation_config None \
    >>"$LOG" 2>&1
SAVED_LORA=$(find logs/at0_lora -type d -name "gs1" | head -1)
if [ -n "$SAVED_LORA" ] && [ -f "$SAVED_LORA/pytorch_lora_weights.safetensors" ]; then
  say "producer wrote $SAVED_LORA"
  $PY train_sana.py --config train_flow_matching.json \
      --model_id "$IMG" --data_root "$IDATA" --logdir logs/at0_lora_resume \
      --max_steps 1 --seed 0 --lora --batch_size 2 \
      --sample_prompts '' --validation_config None \
      --lora_resume "$SAVED_LORA" >>"$LOG" 2>&1 \
    && say "resume loaded" || say "CHECK-3b-FAIL"
  $PY - "$IMG" "$SAVED_LORA" "$AT0/consumer_sample.png" <<'EOF' >>"$LOG" 2>&1
import sys, torch
from diffusers import SanaPipeline
from diffusers.utils import load_image
model_id, lora_dir, out = sys.argv[1:4]
pipe = SanaPipeline.from_pretrained(model_id, torch_dtype=torch.bfloat16).to("cuda")
info = pipe.load_lora_weights(lora_dir)
n = sum(1 for k, v in pipe.get_peft_config(0).items() for _ in v.target_modules) \
    if hasattr(pipe, "get_peft_config") else None
print("consumer loading_info:", info)
img = pipe("a red circle centered on a checkerboard", num_inference_steps=5,
           guidance_scale=4.5, height=512, width=512).images[0]
img.save(out)
print("consumer wrote", out)
EOF
  [ -f "$AT0/consumer_sample.png" ] && say "CHECK-3-OK" || say "CHECK-3c-FAIL consumer sampling"
else
  say "CHECK-3-FAIL no LoRA save found under logs/at0_lora"
fi

# ---------------------------------------------------------------- CHECK 4 --
say "=== CHECK 4: teacher on a VIDEO base (spec.backbone_class resolution) ==="
# safetensors.torch.load_model wants the transformer state-dict file; the HF
# snapshot's transformer subfolder ships exactly that.
TDIR=$(find /root/.cache/huggingface/hub -path "*SANA-Video*/snapshots/*/transformer" -type d | head -1)
TFILE=$(find "$TDIR" -name "*.safetensors" | head -1)
say "teacher checkpoint: $TFILE"
$PY train_sana.py --config train_sana_video.json --is_video \
    --model_id "$VIDEO" --data_root "$VDATA" --logdir logs/at0_teacher \
    --max_steps 1 --seed 0 --param_drift_every 0 \
    --teacher "$TFILE" --teacher_model_id "$VIDEO" \
    --batch_size 1 --resolution 384 --gradient_checkpointing \
    --te_quantization none \
    --sample_prompts '' --validation_config None \
    >>"$LOG" 2>&1 \
  && say "CHECK-4-OK" || say "CHECK-4-FAIL (see $LOG)"

say "=== at0 SANA checks complete; dumps+logs under logs/ and dumps/ ==="
