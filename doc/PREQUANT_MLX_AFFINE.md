# Pre-quantized MLX-affine repos — format, loader, limits

Loading community checkpoints that **already arrive 8-bit quantized** instead of
paying for a bf16 download plus quantize-on-load. Written 2026-12-11 while
validating `mzbac/Z-Image-Turbo-8bit` on the GPU box (bd `EveryDream2trainer-8pz` /
`-1qe`).

| | |
|---|---|
| Code | `model/mlx_affine.py` (format), `model/diffusers_training_model.py::_load_prequantized_pipeline` (integration) |
| Reference repo | `mzbac/Z-Image-Turbo-8bit` (7.74 GB, 27 s on the box) |
| Detector | root `quantization.json` with `mode == "affine"` (top level or in any `layers[]` entry) |
| Verified on | RTX 5060 Ti (16 GB), 15 GB system RAM, torch 2.15.0+cu132, diffusers 0.42.1, torchao 0.18.0 |
| Tests | `test/test_mlx_affine.py` (14, zero download), `test/test_diffusers_training_model.py` (fake-repo fixture) |

---

## What "already quantized" means on disk

MLX affine quantization is **asymmetric**: codes are *unsigned* in `[0, 2**bits)`
and each group stores a scale **and** a bias (the group minimum). A quantized
`nn.Linear` weight `[out, in]` is three tensors under the ordinary diffusers key
names:

| Stored key | dtype | shape | meaning |
|---|---|---|---|
| `<name>.weight` | U32 | `[out, in // 4]` | 4 uint8 codes per word, little-endian (byte0 = first code) |
| `<name>.scales` | F32 | `[out, ceil(in / 32)]` | per-input-group step |
| `<name>.biases` | F32 | `[out, ceil(in / 32)]` | per-input-group minimum |

Dequantization is `weight = q.float() * scales_expanded + biases_expanded`
(:func:`model.mlx_affine.dequant_affine`). Everything else — RMSNorm weights,
adaLN biases, embedders, patch projection — is stored as plain F32 under its usual
key and passes through untouched.

Verified against the real shards (12 quantized Linears sampled evenly across
`mzbac/Z-Image-Turbo-8bit`, compared with `Tongyi-MAI/Z-Image-Turbo`):

```
LAYOUT tensors=1061 quantized_linears=270 plain_weights=211 reference_tensors=521
SAMPLED quant=12 rel_l2 min=0.00478 median=0.00489 max=0.00548
```

Three facts worth knowing:

1. **The error is int8/group-32, nothing else.** `bf16_floor` measured `0.00000`:
   the dense repo's "fp32" tensors hold bf16-exact values, so a bf16 load of the
   dense checkpoint and a dequantized load of this one start from the same numbers.
   The ~0.5 % is entirely quantization.
2. **Byte order and signedness are load-bearing.** Little-endian unsigned codes
   give 0.0048; the signed-int8 and big-endian hypotheses were measured at 2.13 and
   1.42 respectively (bd 8pz forensics). Do not "simplify" `unpack_u32_to_uint8`.
3. **Key names are already diffusers-style.** The shard prefix `layers.` maps 1:1 to
   `ZImageTransformer2DModel.layers`, so the mapping is identity — only the
   U32→bf16 step differs.

### Why `from_pretrained` cannot read these repos

`transformer/` ships `model-00001-of-00002.safetensors` with **no
`diffusion_pytorch_model.safetensors[.index.json]`**, which is what diffusers'
component loader looks for. Worse, a U32 "weight" with sibling `.scales`/`.biases`
keys is meaningless to it. So detection happens *before* `from_pretrained` and the
components are built standalone:

```
_detect_prequantized(model_id) == "mlx_affine"
  → _load_prequantized_pipeline
      backbone : meta-build from transformer/config.json
                 → load_prequant_safetensors_dir(strict=True, assign=True) → bf16
      vae      : spec.vae_class.from_pretrained(repo, subfolder="vae")
      scheduler/ tokenizer : from the repo
      text_encoder : from spec.prequant_te_fallback (see Limits)
```

`components_quantized` records what the loader *did* to each component so a
downstream quantizer cannot be applied twice; pairing a pre-quantized repo with
`--backbone_quantization int4/int8` (bitsandbytes) raises by name rather than
half-applying a mapping.

---

## Usage

```bash
# 1. fidelity against the dense reference (CPU-only, ~1 min, no GPU needed)
python scripts/prequant_validate.py --check weights \
    --model-id mzbac/Z-Image-Turbo-8bit --reference Tongyi-MAI/Z-Image-Turbo

# 2. loader + host RAM (CPU or GPU)
python scripts/prequant_validate.py --check load \
    --model-id mzbac/Z-Image-Turbo-8bit --backbone-quantization torchao_int8 \
    --te-quantization torchao_int8 --rank 16 --training_adapter \
    ostris/zimage_turbo_training_adapter

# 3. VRAM through the real training seams
python scripts/qlora_vram_probe.py --model-id mzbac/Z-Image-Turbo-8bit --base zimage \
    --backbone-quantization torchao_int8 --te-quantization torchao_int8 \
    --resolution 1024 --rank 16 --steps 3

# 4. end to end: step-0 samples, then training + LoRA save
python train_diffusers.py --config train_zimage_prequant.json
```

`train_zimage_prequant.json` is the validated config: `mzbac/Z-Image-Turbo-8bit`,
1024 px, rank-16 attention LoRA, `torchao_int8` backbone *and* text encoder, the
frozen `ostris/zimage_turbo_training_adapter` de-distiller, `offload_vae`, and
`sample_prompts_zimage.json`.

---

## Measured results

RTX 5060 Ti (15 850 MiB), 15 GB system RAM + 8 GB swap, torch 2.15.0+cu132,
diffusers 0.42.1, transformers 5.22.1, torchao 0.18.0,
`PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`. Config: 1024 px, batch 1,
rank-16 attention LoRA, gradient checkpointing on, `--backbone_quantization
torchao_int8 --te_quantization torchao_int8`.

### Fidelity (scripts/prequant_validate.py --check weights)

| | |
|---|---|
| Repo layout | 1061 tensors = 270 quantized Linears + 211 plain weights (+ the `.scales`/`.biases` pseudo-keys) |
| Dense reference | `Tongyi-MAI/Z-Image-Turbo`, 521 tensors |
| rel L2, 12 sampled Linears | min **0.00478**, median **0.00489**, max **0.00548** |
| bf16 floor of the dense repo | **0.00000** (its "fp32" tensors hold bf16-exact values) |
| Plain (unquantized) tensors | `bit_identical=True`, rel L2 0.000000 |
| Download | 7.74 GB in 27 s |

### Loader + host cost (--check load)

| | |
|---|---|
| Detect | `detected=mlx_affine` |
| Load wall time | **146.7 s** (read shards → dequant → strict load → torchao int8 → TE → LoRA) |
| `components_quantized` | `{'transformer': 'torchao_int8', 'text_encoder': 'torchao_int8'}` |
| `is_kbit_prepared` | **True** — gradient checkpointing came from the loader, not a flag |
| Backbone census | 6.17 B params, 276 `Int8Tensor` + 517 `Parameter`, device `cuda:0` |
| Text encoder census | 4.02 B params, 252 `Int8Tensor`, device `cuda:0` |
| VAE | 0.08 B params, device `cpu` (`--offload_vae`) |
| LoRA | 272 trainable tensors, 16.7 M params |
| Tiny forward | loss 1.799, finite |
| **Peak host RSS** | **≈13.6 GiB (13 953 MiB)** of a 15 GB box — see Limits |

### VRAM (scripts/qlora_vram_probe.py)

Same box, same flags, fresh process. `Tongyi-MAI/Z-Image-Turbo` numbers are the
bd at0 rows already in doc/QLORA_VRAM.md.

| Stage (peak reserved) | pre-quantized `mzbac` | dense `Tongyi-MAI` |
|---|---|---|
| load wall time | **136 s** (7.7 GB read) | **203 s** (33 GB read + quantize on load) |
| after load | 10 392 | 6 544 |
| text encode | 10 468 | 6 996 |
| VAE encode | 11 948 | 7 870 |
| **first step / steady** | **12 948** | **8 810** |
| GPU free at peak | 2 600 | 6 738 |
| backbone census | 276 `Int8Tensor` | 276 `Int8Tensor` (identical) |
| text-encoder census | `devices=['cuda:0']` | `devices=['meta']` |

Read the 4.0 GiB difference as **text-encoder placement, not quantization**: the
backbone census is byte-identical between the two rows, but the dense route loads
through diffusers' pipeline quantizer, which on a 15 GB box takes its CPU-offload
branch and parks Qwen3 in system RAM (`meta`), while the pre-quantized branch loads
the encoder standalone with `device_map="balanced"` and puts it on the GPU. Both
configurations fit a 16 GB card at batch 1 / 1024 px; the pre-quantized one has
2.6 GiB left rather than 6.6 GiB, so it is the row to re-measure before using it for
batch ≥2. Options that close the gap: `--offload_text_encoder`, prompt-embedding
caching (bd `EveryDream2trainer-iic`), or `--free-te` in the probe.

Loss on the probe's synthetic step was finite and stable (0.61112 across steps 0–2,
by construction: the probe reuses latents/noise/timesteps and never steps the
optimizer — see doc/QLORA_VRAM.md's "What these numbers do not include", and note
that this exact gap hid a training-step crash, bd `EveryDream2trainer-991`).

### End to end (train_diffusers.py --config train_zimage_prequant.json)

| | |
|---|---|
| Step-0 samples | 2 written to `<logdir>/samples/*.jpg` **before any training step**, 16.4 s/image at 1024 px, 9 steps, cfg 0 |
| Step-0 image quality | 1024×1024, mean 0.66–0.68, std 0.24–0.27, 53–65 k unique colors, spatial structure 0.95–0.97 (adjacent-pixel difference is ~3 % of random-pair difference — noise/mush scores near 0) |
| Training | 15 steps, 3.05 min total (2.5 min stepping), finite losses |
| Save | `pytorch_lora_weights.safetensors` + `model_id.txt` at `ckpts/zimage_prequant-ep00-gs00015-n000016/` |
| Sample rounds that failed | 0 (`grep -c "caught exception"` on the run log) |

---

## Limits (v1 is transport only)

- **The int8 is a file format, not the training dtype.** v1 dequantizes to bf16 and
  trains from there. To get an 8-bit *training* backbone you still ask for
  `--backbone_quantization torchao_int8`; what this path saves is the 33 GB bf16
  download and the quantize-on-load pass, not VRAM. Direct subclass ingest
  (train on the int8 without materializing bf16) is v2 — bd `EveryDream2trainer-72x`.
- **Host RAM is the gate, not VRAM.** Measured peak resident set: **13 953 MiB
  (~13.6 GiB)** against a 15 GB box with 8 GB swap, for a 136 s load
  (`--check load` prints `HOST_RSS peak_mb=`). The dequantized 6.17 B transformer is
  ~12.3 GB of bf16 in system memory before it is quantized or moved to the GPU, so
  an 8 GB-RAM host cannot take this route at all and a 16 GB host will lean on swap.
  `--backbone_quantization torchao_int8` is what bounds it: the loader quantizes on
  CPU and frees the bf16 before loading anything else. v2
  (bd `EveryDream2trainer-72x`) removes the spike entirely by ingesting the int8
  without materializing bf16.
- **bitsandbytes is refused, torchao is accepted.** bnb cannot consume a dequantized
  dense module in the QLoRA flow it supports here; `torchao_int8/int4/fp8` work
  because ED2 applies `torchao.quantize_` to the dequantized module on CPU.
- **The text encoder comes from the canonical repo.** `mzbac`'s
  `text_encoder/model-*.safetensors` are quantized the same way, but transformers
  has no affine→dense ingest hook, so v1 downloads the Qwen3-4B encoder from
  `spec.prequant_te_fallback` (`Tongyi-MAI/Z-Image-Turbo`). The transformer is the
  big win (~7 GB vs 33 GB); the encoder is a second, smaller download that
  `--te_quantization` still shrinks. Recorded as v2 work on bd 8pz.
- **PEFT cannot `merge()` a torchao backbone** (`TorchaoLoraLinear was instantiated
  without get_apply_subclass` warning). LoRA *saving* works — the validated run wrote
  `pytorch_lora_weights.safetensors` — but bake/merge paths need the base loaded
  through diffusers' `TorchAoConfig` instead.
- **`--training_adapter` with a multi-file repo picks the first weights file.**
  `ostris/zimage_turbo_training_adapter` ships v1 and v2; diffusers logs
  "`zimage_turbo_training_adapter_v1.safetensors` is going to be loaded". Pin a
  version by passing a local path to the specific `.safetensors` file
  (`_split_adapter_path` turns a file path into `(dir, weight_name)`).

## Sampling a modern base (fixed while validating this, bd 1qe)

Loading worked; sampling silently did not, because `SampleGenerator.generate_samples`
catches every exception and prints `caught exception` — so a Z-Image run saved **zero
images** and the log still looked healthy. Four legacy assumptions had to go, each
now guarded by a unit test:

| Mismatch | Fix |
|---|---|
| Compel (an SD-era prompt encoder) built for Z-Image's Qwen3 chat-template encoder | `self_conditioning_pipe` set from `model.spec` at pipe-build time; `_compel_for()` returns None |
| SD3-era `pooled_prompt_embeds` / `guidance_rescale` are `TypeError` on `ZImagePipeline.__call__` | `_call_kwargs()` filters against the pipeline's real signature |
| `set_timesteps(**kwargs)` hid `sigmas`, so `retrieve_timesteps` refused Z-Image's custom schedule | named `sigmas`/`mu`/`timesteps` parameters (Flux-style extras still pass through `**kwargs`) |
| fp16 CUDA `autocast` wrapped a bf16 pipeline → VAE conv got Half input, BFloat16 bias | `_use_autocast()` off for spec-driven pipes (the Sana rule, generalized) |
| `--offload_vae` left VAE weights on CPU while latents were on CUDA | `aux_staged_for_sampling()` stages VAE/text encoders for the pass and restores them after |

Sampling recipe for Z-Image-**Turbo** (from the repo README): `num_inference_steps=9`,
`guidance_scale=0`. That is what `sample_prompts_zimage.json` ships, with
`generate_pretrain_samples: true` so a run writes step-0 images **before** it trains —
the cheapest possible proof that the loaded weights are the model they claim to be.
The frozen `--training_adapter` is disabled during sampling (bd s6t.6), so step-0
samples come from the pre-quantized base alone.

**Always check for the PNGs, not the exit code.** `grep "caught exception" log` too.

---

## Files

| File | Role |
|---|---|
| `model/mlx_affine.py` | U32 unpack, affine dequant, whole-repo state dict |
| `model/diffusers_training_model.py` | `_detect_prequantized`, `_load_prequantized_pipeline`, double-quantization guard |
| `model/bases.py` | `prequant_te_fallback` per base + the Z-Image format comment |
| `scripts/prequant_validate.py` | `--check weights` (fidelity vs dense), `--check load` (loader + host RSS) |
| `scripts/qlora_vram_probe.py` | VRAM through the real seams |
| `train_zimage_prequant.json`, `sample_prompts_zimage.json` | validated end-to-end config |
| `doc/QLORA_VRAM.md` | the VRAM table this path is compared against |
