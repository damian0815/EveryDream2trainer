# QLoRA VRAM — measured on modern diffusers bases

Real peak-VRAM measurements for LoRA/QLoRA training on the spec-driven
(``TrainBaseSpec``) modern bases, taken on hardware rather than estimated from a
spreadsheet. Written 2026-12-10.

| | |
|---|---|
| Measured on | vast.ai box, **NVIDIA RTX PRO 4500 Blackwell** (sm_120), 32 GB visible (32118 MiB), driver 595.91.07 |
| Software | torch 2.11.0+cu130, diffusers 0.42.0, transformers 5.20.2, bitsandbytes 0.50.2, torchao 0.18.0 |
| Model | `Tongyi-MAI/Z-Image-Turbo` (snapshot `f332072a`), already in the local HF cache |
| Harness | `scripts/qlora_vram_probe.py` — one forward+backward per step through the **real** seams: `load_diffusers_model` → PEFT LoRA + k-bit prep → `encode_conditioning` → `encode_latents` → `compute_diffusers_loss` |
| Method | each config runs in a **fresh process** (peak CUDA stats are per-process); PyTorch allocator left at defaults (no `expandable_segments`), so fragmentation is included the way a real run sees it |

**Not measured: Krea 2.** `krea/Krea-2-Raw` is license-gated and the box token got
`403 Cannot access gated repo` on the weight files (it can list the repo, not
download it). The Krea 2 figures at the end are an explicit extrapolation, labelled
as such.

---

## Results — Z-Image-Turbo, 1024×1024, batch 1, LoRA rank 16 (attention only), gradient checkpointing on

`peak_alloc` is the highest CUDA allocation during the first training step
(forward + backward); `peak_reserved` is what the card must actually have free.
Use `peak_reserved` for card sizing.

| Backbone quantization | Text encoder | Resident after load | Peak alloc | **Peak reserved** | Fits |
|---|---|---|---|---|---|
| bitsandbytes NF4 (`int4`) | int4 | 5 797 MiB | 9 288 | **10 332** | 12 GB tight, 16 GB easy |
| TorchAO int8 (`torchao_int8`) | int4 | 8 658 | 11 182 | **11 642** | 16 GB |
| TorchAO fp8 (`torchao_fp8`) | int4 | 8 661 | 11 266 | **11 992** | 16 GB |
| bitsandbytes int8 (`int8`) | int4 | 8 695 | 21 974 | **23 610** | 32 GB only |
| none (bf16 backbone) | int4 | 14 569 | 16 755 | **17 220** | 24 GB |
| bitsandbytes NF4 | **bf16** | 10 914 | 14 404 | **15 224** | 16 GB |
| bitsandbytes NF4 | int4, **batch 2** | 5 794 | 12 753 | **14 818** | 16 GB |
| bitsandbytes NF4 | int4, **no grad ckpt** | — | OOM | **> 30 720** | not on 32 GB |

### Headline conclusions

1. **`--backbone_quantization int8` (bitsandbytes) is a trap.** Its resident weight
   size (5 937 MiB measured, 1.009 bytes/param) is the same as TorchAO int8's
   (~5.9 GiB), but its **step** needs 13.3 GiB of transient workspace versus 2.5 GiB
   for TorchAO — LLM.int8 dequantizes *and* keeps an outlier decomposition per
   Linear. 23.6 GiB reserved for a 6B model at batch 1 makes it the worst option
   here, worse than not quantizing at all in peak terms.
2. **If you want 8-bit, use TorchAO** (`torchao_int8` / `torchao_fp8`): 11.6 GiB
   reserved, i.e. a 16 GB card, and no `mslk` dependency.
3. **If you want the smallest footprint, use bitsandbytes NF4** (`int4`): 10.3 GiB
   reserved.
4. **QLoRA is not required for Z-Image on 24 GB.** The bf16 backbone with an int4
   text encoder trains at 17.2 GiB reserved. Quantizing the backbone is what buys
   you a 12–16 GB card.
5. **Gradient checkpointing is mandatory** at this model size: without it, even NF4
   exceeded a 32 GB card.
6. **Text-encoder cost is the cheapest thing to remove**: bf16 → int4 for the
   Qwen3-4B encoder saved 5.1 GiB of peak (14 404 → 9 288 alloc).

### Where the bytes are (Z-Image-Turbo composition, measured)

| Component | Params | bf16 resident | int8 (bnb) | NF4 (bnb) | int4 (torchao) |
|---|---|---|---|---|---|
| `ZImageTransformer2DModel` (dim 3840 × 30 layers + 2 refiners) | **6.17 B** | 11 771 MiB (2.000 B/p) | 5 937 MiB (1.009 B/p) | 3 064 MiB (0.521 B/p) | ~6 060 MiB (see caveat) |
| Qwen3-4B text encoder | 4.02 B | 8 045 MiB | 4 300 MiB | 2 530 MiB (0.660 B/p) | ~2 700 MiB |
| FLUX VAE (`AutoencoderKL`, f8/16ch, never quantized) | 84 M | 168 MiB | — | — | — |
| LoRA r16 on `to_q,to_k,to_v,to_out.0` | 16.7 M (272 tensors) | 32 MiB | 32 MiB | 32 MiB | 32 MiB |

Census caveat: **TorchAO byte figures from the probe's `WEIGHTS` line are wrong** —
an `Int8Tensor`/`Float8Tensor` reports its pre-quantization bf16 storage (2.000
bytes/param), and walking the subclass raises `RuntimeError: Attempted to access the
data pointer on an invalid python storage`. Derive the torchao footprint from
`STAGE after_load` minus the other components (torchao int8 ≈ 8 658 − 2 530 − 168 −
32 ≈ **5 928 MiB**, i.e. 0.96 bytes/param).

### Stage attribution (NF4 backbone + int4 text encoder)

| Stage | Peak alloc | Delta over resident |
|---|---|---|
| after load (weights + LoRA) | 5 797 | — |
| text encode (one caption, 19 tokens after the Qwen chat template) | 6 044 | +247 MiB |
| VAE encode of a 1024² image | 7 360 | +1 563 MiB |
| **train step (fwd + bwd)** | 9 288 | +3 491 MiB |

So at 1024² with checkpointing: weights 5.7 GiB, VAE encode +1.5 GiB, step +3.4 GiB.
Batch 2 added +3.5 GiB peak (9 288 → 12 753), i.e. activations scale roughly linearly
with batch and the step is the dominant cost.

---

## Results — Z-Image-Turbo on a 16 GB consumer card (2026-12-11, bd at0)

Weights: upstream **`Tongyi-MAI/Z-Image-Turbo`** (fp32 checkpoint), quantized at
load time by the pipeline-level quantizer — not the pre-quantized
`mzbac/Z-Image-Turbo-8bit` repo, which is compared against it in the next section
(bd 8pz landed 2026-12-11; see doc/PREQUANT_MLX_AFFINE.md).

Measured on **RTX 5060 Ti** (15 850 MiB, sm_120), container with **15 GB system
RAM** + 8 GB swap. Stack: torch 2.15.0, diffusers 0.42.1, transformers 5.22.1,
accelerate 1.15.0, bitsandbytes 0.50.2, torchao 0.18.0, peft 0.21.2,
`PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`. Same probe, config:
`--backbone-quantization torchao_int8 --te-quantization torchao_int8
--resolution 1024 --rank 16 --steps 3`.

| Stage | Peak alloc | Peak reserved | GPU free |
|---|---|---|---|
| after_load | 6 377 | **6 544** | 9 432 |
| text_encode | 6 816 | **6 996** | 9 290 |
| vae_encode | 7 626 | **7 870** | 7 742 |
| first step / steady | 8 578 | **8 810** | 6 738 |

Reads as **fits a 16 GB card with ~6.6 GiB headroom** — but the config differs
from the table above in one load-bearing way: this box's system RAM forces
diffusers' `device_map="balanced"` into its **CPU-offload branch**, so the
text encoder census reads `devices=['meta']` — the 4.02B Qwen3 encoder is NOT
VRAM-resident (weights materialize per forward via the accelerate hook). The
8.8 GiB is therefore *not* an improvement over the 32 GB box's 11.6 GiB
torchao-int8 + int4-TE figure; it is the same pipeline with the TE parked in
system RAM. Expect slow text encoding and prompt-embedding caching to matter.

Steps 0–2 report an identical loss (0.60796) **by design**: the probe reuses the
same latents/noise/timesteps and never takes an optimizer step — it measures
VRAM of the fwd+bwd seam, not convergence.

## Pre-quantized repo vs quantize-on-load, same box (2026-12-11, bd 8pz / 1qe)

`mzbac/Z-Image-Turbo-8bit` (MLX-affine int8, loaded through
`model/mlx_affine.py`) against the dense `Tongyi-MAI/Z-Image-Turbo` rows above.
Identical flags: `--backbone-quantization torchao_int8 --te-quantization
torchao_int8 --resolution 1024 --rank 16 --steps 3`, gradient checkpointing on,
fresh process each.

| Peak reserved | pre-quantized `mzbac` | dense `Tongyi-MAI` |
|---|---|---|
| load wall time | **136 s** (7.7 GB) | **203 s** (33 GB) |
| after_load | 10 392 | 6 544 |
| text_encode | 10 468 | 6 996 |
| vae_encode | 11 948 | 7 870 |
| **first step / steady** | **12 948** | **8 810** |
| backbone census | 276 `Int8Tensor` | 276 `Int8Tensor` |
| text encoder devices | `cuda:0` | `meta` |

What this says, and what it does not:

1. **The quantization is the same.** Backbone censuses match tensor-for-tensor;
   dequantizing the repo and re-quantizing with torchao costs nothing measurable in
   VRAM or loss (probe loss 0.61112, finite; weight fidelity vs dense is 0.5 % rel L2
   — doc/PREQUANT_MLX_AFFINE.md).
2. **The 4.1 GiB difference is text-encoder placement, not the checkpoint.** The
   dense route goes through diffusers' pipeline quantizer, which on 15 GB RAM takes
   the CPU-offload branch (`devices=['meta']`). The pre-quantized route loads the
   fallback encoder standalone with `device_map="balanced"`, which puts Qwen3 on the
   GPU. Both fit 16 GB at batch 1; the pre-quantized route has 2.6 GiB left instead
   of 6.7, so re-measure before pushing batch ≥2.
3. **What it buys is the download and the load pass**: 7.7 GB instead of 33 GB,
   136 s instead of 203 s, and no dependency on the bf16 weights existing locally.
4. **What it costs is host RAM**: ~13.6 GiB peak resident during the dequant spike
   (bf16 materialization before quantization), which is a hard floor on small-RAM
   hosts. v2 (bd 8pz.72x) removes it.

Probe note: `scripts/qlora_vram_probe.py` now stages the text encoder and VAE with
`model.load_textenc_to_device` / `load_vae_to_device` before those stages, mirroring
`train_diffusers.py`. The pre-quantized loader places only the backbone on-device, so
without staging the probe hit "Input type (CUDABFloat16Type) and weight type
(CPUBFloat16Type)". Rows measured before this change are unaffected (the dense
pipeline path already left those components placed).

### The bitsandbytes int4 text-encoder crash (box-RAM-limited, not an ED2 bug)

The intended config (`--te-quantization int4`, bnb NF4) fails to **load** on
this box: `RuntimeError: Tensor.item() cannot be called on meta tensors` from
`bnb Linear4bit._save_to_state_dict → quant_state.as_dict → offset.item()`.
Chain: pipeline RAM budget → diffusers `load_sub_model` takes
`device_map[""] == "cpu"` (offload branch; it logs *"Some parameters are on the
meta device because they were offloaded to the cpu."*) → `accelerate`
`dispatch_model → attach_execution_device_hook` probes
`len(module.state_dict()) > 0` on child modules whose bnb quant-state is still
meta. This is the known upstream bnb/accelerate meta-quant-state interaction
(bnb#1525 family) — torchao tensor subclasses survive the identical meta/offload
state (probe 3 above). The old 32 GB-RAM box never entered the offload branch,
which is why this path was clean on 2026-12-10. **Consequence: any run using
`--te_quantization int4/int8` (bnb) through the pipeline-level quantizer needs
enough system RAM for `balanced` to skip CPU-offload** — on small-RAM hosts use
`torchao_*` TE quantization or a bigger box (bd at0 SANA checks 2/4 ride this
exact path).

**Workaround added (bd 955):** `--pipeline_max_memory` (train_sana.py) /
`--pipeline-max-memory` (probe) passes an explicit budget to
`from_pretrained(max_memory=...)` — bare size = CPU budget (`40GiB`), or JSON
(`'{"cpu": "40GiB", "0": "15GiB"}'`) — so `balanced` sizes placement from that
instead of free RAM, and skips the offload branch when the pipeline genuinely
fits. It cannot manufacture RAM: if the bf16 footprint exceeds physical memory
bnb TE still won't load there — that's the upstream bug, and the loader's error
hint now names both escapes.

---

## What these numbers do **not** include

Every one of these adds to the figures above — treat the table as a floor:

- **No optimizer step.** Grads are computed, never applied, so Adam moments are
  absent. For LoRA r16 that is small (~100 MiB in fp32 Adam, less with
  `optimizer-adamw8bit.json`); a rank-32 all-Linear adapter (~110 M params) adds
  ~0.5–1.5 GiB.
- **No validation sampling.** Sample generation decodes latents through the VAE and
  runs the full pipeline; at 1024² budget several extra GiB, or use TAEF1 previews /
  `--offload_vae` / `--offload_text_encoder`.
- **No DPO reference or teacher backbone** — that is a second full backbone resident
  (+3 to +12 GiB depending on quantization).
- **No EMA of the backbone.** Under QLoRA a backbone EMA is not viable (the base is
  quantized and frozen); only LoRA-EMA applies, which is small.
- **Single bucket.** 1024² square. Multi-aspect training at e.g. 1536×832 raises the
  token count above 4 096 and the step cost with it.
- **Single process, one GPU.** DDP duplicates the whole resident set per rank; this
  also means `s6t.6`'s QLoRA path has not been exercised with the nibble accumulator,
  which slices batches smaller (that *reduces* activation peak).
- **No data pipeline extras** (captioning/vision models such as DINO or CLIP-ViT if
  enabled).
- Measured with `TE` alive; a real run caches prompt embeddings, so the steady-state
  figure is lower than the text-encode stage suggests.

---

## Krea 2 — extrapolated, NOT measured

Blocked on the Krea Community License grant (403). Method: Z-Image numbers scaled by
parameter count (13.14 B / 6.17 B = 2.13×) for weights, plus a 25–40% uplift on the
step delta (Krea 2 has hidden 6144 vs 3840 and SwiGLU 16384, but a similar 4 096-token
image sequence at 1024² and 28 vs 30 blocks).

| Config | Estimated resident | Estimated peak reserved | Card |
|---|---|---|---|
| `torchao_int8` + int4 Qwen3-VL-4B + fp32 Qwen-Image VAE | ~16 GiB | **~21 GiB** | 24 GB |
| `int4` (bnb NF4) + int4 TE | ~10 GiB | **~15 GiB** | 16–20 GB |
| `int8` (bnb) | ~14 GiB | **~30 GiB** | 32–48 GB — avoid, see conclusion 1 |
| bf16 backbone | ~26 GiB | **~33 GiB** | 48 GB |

Treat these as planning numbers only. Independent corroboration from other trainers,
which is what the estimates were sanity-checked against: ai-toolkit Krea 2 quantized
runs measured ~21.6 GiB peak on a 24 GB card, musubi-tuner fits Krea 2 int8 on 16 GB
only by swapping 18 blocks to system RAM, and ~48 GB without gradient checkpointing.

---

## Reproducing

```bash
# from the repo root, on the GPU box (system python if it ships the CUDA stack;
# otherwise `uv sync` + the extras per doc/REMOTE_GPU.md, then .venv/bin/python)
bash scripts/remote_gpu.sh --host <user@host:port> -i <key> --path <remote repo> up

python scripts/qlora_vram_probe.py --base zimage \
    --backbone-quantization int4 --te-quantization int4 \
    --resolution 1024 --rank 16 --steps 3
```

Useful flags: `--backbone-quantization {none,int8,int4,bnb_int8,bnb_int4,torchao_int8,torchao_int4,torchao_fp8}`,
`--no-grad-checkpointing` (sizes what checkpointing saves), `--free-te` (emulates
cached prompt embeddings), `--batch-size`, `--resolution`, `--training-adapter`
(frozen de-distillation LoRA, e.g. `ostris/zimage_turbo_training_adapter`),
`--pipeline-max-memory` (explicit dispatch budget, bd 955).

Each run prints `STAGE name=<stage> alloc=… peak_alloc=… peak_reserved=…` lines plus a
`WEIGHTS` census whose `storage=` field is the proof the quantizer actually applied
(`Params4bit`/`Int8Params` for bnb, `Int8Tensor`/`Float8Tensor` for torchao; a plain
`Parameter`-only census means you measured full precision).

---

## Bugs this found (both fixed)

1. **`--backbone_quantization` crashed on every modern base.**
   `peft.prepare_model_for_kbit_training(..., use_gradient_checkpointing=True)` calls
   `model.enable_input_require_grads()` and, when absent,
   `model.get_input_embeddings().register_forward_hook(...)` — diffusers
   `ModelMixin` has neither, so the load died with `AttributeError:
   'ZImageTransformer2DModel' object has no attribute 'get_input_embeddings'`.
   Gradient checkpointing now comes from the diffusers API for both backends and peft
   is called with `use_gradient_checkpointing=False` (kept for its bnb fp16→fp32
   module upcast). SANA never exposed this because its spec still declares an empty
   `quantize_trainable`. Fixed in `model/diffusers_training_model.py::_prepare_kbit_backbone`.
2. **Training timesteps must be grid values.** `add_noise → scale_noise →
   index_for_timestep` matches timesteps *exactly* against `scheduler.timesteps`;
   continuous `rand()*1000` values raise `IndexError`. The driver samples indices via
   `TrainFlowMatchEulerDiscreteScheduler.get_shifted_timesteps` (as
   `train_sana.py` does) — the probe now does the same.

## Beads

- `EveryDream2trainer-s6t.6` — zimage base, QLoRA eligibility, contract tests (in progress)
- `EveryDream2trainer-59f` — krea2 base: forward adapter, Qwen-Image channel norm, 4D conditioning
- `EveryDream2trainer-s6t.7` — TorchAO backend (`torchao_int8/int4/fp8`) for backbone + text encoder, shared `VALID_QUANT_MODES` vocabulary
- `EveryDream2trainer-8pz` — load **already-quantized** repos (e.g. `mzbac/Z-Image-Turbo-8bit`, which ships a root `quantization.json` with per-layer `{bits:8, group_size:32, mode:"affine"}`) as trainable backbones
- `EveryDream2trainer-at0` — GPU parity for the s6t.2 loader rewrite (this document's runs are the first real-weights exercise of that loader; Z-Image loaded and trained 3 steps cleanly on diffusers 0.42.0 + transformers 5.20.2)
