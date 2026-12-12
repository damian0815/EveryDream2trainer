# `debug/sana_ref` — vendored official Sana video training reference

**What this is:** hand-picked, verbatim excerpts of the *official* [NVlabs/Sana](https://github.com/NVlabs/Sana)
video training code, kept as ground truth for the 1:1 input-comparison harness
(beads `EveryDream2trainer-2up` / `2up.1`, investigation in `doc/SANA_VIDEO_DEBUG.md`).

**What this is NOT:** importable, runnable production code of this repo. The excerpts preserve upstream
indentation and reference upstream names (`config`, `accelerator`, `vae_encode`, …) that do not exist here.
**Nothing in `train_sana.py`, `core/`, `model/`, `data/`, or `optimizer/` may import from this directory.**
Do not edit files here to "fix" or "modernize" them — edits must be re-verified against the pinned commit.

## Provenance (pinned)

| item | value |
|---|---|
| Upstream repo | `NVlabs/Sana` — https://github.com/NVlabs/Sana |
| **Pinned commit** | `890e5000edb08ffbdaab3e5b0d6fbe25a8b2b3b7` (branch `main`, 2026-10-29, `ci: run Dependabot action updates monthly (#561)`) |
| Entry point vendored | `train_video_scripts/train_video_ivjoint.py` + `train_video_ivjoint.sh` → config `configs/sana_video_config/Sana_2000M_480px_AdamW_fsdp.yaml` |
| Model targeted | **SANA-Video 2B 480p** — upstream weights `hf://Efficient-Large-Model/SANA-Video_2B_480p` (`.pth`), the version of which `Efficient-Large-Model/SANA-Video_2B_480p_diffusers` is a diffusers port. **NOT** Sana Video 2.0, **NOT** the `1600M … _chunk` variant (`train_video_ivjoint_chunk.py`), **NOT** `train_longsana.py` / `train_sana_wm_stage1.py`. |
| License | **Apache-2.0** — verified at the pinned commit: repo-root `LICENSE` is the Apache-2.0 text, and every vendored source file carries `# SPDX-License-Identifier: Apache-2.0` in its header. |
| Extracted | 2026-11-01 |

Re-fetch and verify (all excerpts are `sed -n` line ranges from the pinned commit; every excerpt in the
files below is prefixed with its `[upstream path lines a-b]` marker):

```bash
git clone https://github.com/NVlabs/Sana && cd Sana && git checkout 890e5000edb08ffbdaab3e5b0d6fbe25a8b2b3b7
sed -n '348,388p' train_video_scripts/train_video_ivjoint.py   # must match the first excerpt of train_step.py
```

## File map

| local file | upstream sources (paths at pinned commit) | comparison area |
|---|---|---|
| `train_step.py` | `train_video_scripts/train_video_ivjoint.py` | 1 — per-step orchestration: VAE encode call, text encode, timestep draw, `training_losses(model, x, t, model_kwargs=dict(y, mask, data_info))`, backward/clip/step |
| `timestep_shift_and_loss.py` | `diffusion/scheduler/iddpm.py`, `diffusion/model/respace.py`, `diffusion/model/gaussian_diffusion.py`, `diffusion/model/dpm_solver.py`, `diffusion/scheduler/flow_euler_sampler.py` | 2 + 5 — sigma/timestep sampling, **flow_shift**, `q_sample`, v-target sign, (un)weighting |
| `vae_wan_encode.py` | `diffusion/model/builder.py`, `diffusion/model/wan/vae.py`, `diffusion/model/utils.py` | 3 — Wan2.1 VAE encode path incl. per-channel latent normalization |
| `text_encoder_gemma.py` | `diffusion/model/builder.py`, `train_video_ivjoint.py`, `diffusion/model/nets/sana_blocks.py`, `diffusion/model/nets/sana.py`, `diffusion/model/nets/sana_multi_scale_video.py`, `diffusion/data/datasets/video/sana_video_data.py` | 4 — Gemma-2 tokenizer/encoder, `select_index`, CHI, null/uncond handling, in-model CFG drop, motion-score caption injection |
| `optimizer_dtype_setup.py` | `train_video_ivjoint.py`, `diffusion/utils/optimizer.py` | 6 — FSDP env, `Accelerator(mixed_precision=…)`, model built fp32, AdamW build, grad clip, EMA policy |
| `video_dataset_frames.py` | `diffusion/data/datasets/video/sana_video_data.py`, `diffusion/data/transforms.py`, `diffusion/data/datasets/utils.py`, `diffusion/model/gaussian_diffusion.py` | harness stages 1–2 (2up.3) — official pyav decode (first-N consecutive frames), `ToTensorVideo`/`ResizeCrop`/`Normalize` transform, `ASPECT_RATIO_VIDEO_480_MS` buckets, `_extract_into_tensor` fp32 cast |
| `vae_dc_ae_encode.py` | `diffusion/model/builder.py` (`get_vae`, `vae_encode`, `vae_decode` AutoencoderDC branches, lines 210-213 / 343-347 / 440-448) | IMAGE (g12.9) stage 3 — AutoencoderDC (DC-AE) deterministic encode `z = ae.encode(images)[0] * scaling_factor` (scaling_factor 0.41407); NO per-channel latent normalization, NO posterior sampling. DC-AE convention is ALREADY-CORRECT on ED image path. |
| `config_sana_image_1_5_1024.yaml` | `configs/sana1-5_config/1024ms/Sana_1600M_1024px_AdamW_fsdp.yaml` | IMAGE (g12.9) ground-truth values: AdamW lr 2e-5, wd 0, eps 1e-10, grad clip 0.1, flow_shift 3.0, logit-normal (mean 0, std 1), mixed_precision bf16, fp32_attention true, DC-AE scaling 0.41407, CHI on, model_max_length 300, y_norm true, sample_posterior true, class_dropout_prob 0.1. |
| `config_sana_video_2b_480p.yaml` | `configs/sana_video_config/Sana_2000M_480px_AdamW_fsdp.yaml` | ground-truth values for everything above (validation_prompts elided; all other lines verbatim) |

## Executable official-side harness tool (not an excerpt)

| file | what it is |
|---|---|
| `run_official_step.py` | The official-side runner of the 2up.3 comparison harness: reconstructs the official `train_video_ivjoint` per-step inputs (vendored excerpts above) on one local clip and writes the same 10 stage dumps as `--debug_dump_dir` on the ED side. Unlike the excerpt files this IS runnable; it imports only repo-level `utils.stage_dump` (never the reverse) plus `diffusers`/`transformers` from the pinned weights dir. |

## Verified: "shift" means the same thing at every site

All five sites implement the **same** monotonic flow-matching time reparameterization
`σ' = s·σ / (1 + (s−1)·σ)` (fixed points 0→0, 1→1; `s>1` moves sampling mass toward high noise).

| site | where | name | value | note |
|---|---|---|---|---|
| official **training** | `diffusion/model/respace.py:551` (vendored) | `flow_shift` | **3.0** (`yaml: scheduler.flow_shift`) | applied once to the base sigma grid at scheduler construction; `q_sample` *and* the model timestep (`timestep_map = σ'·1000`) read the shifted grid |
| official DPMS validation | `dpm_solver.py` `time_uniform_flow` (vendored) | `flow_shift` | **7.0** (`inference_flow_shift`) | same formula + `.flip()` for the descending solver order |
| official FlowEuler sampler | `flow_euler_sampler.py:36` (vendored) | `flow_shift` | default 3.0 | literally constructs `FlowMatchEulerDiscreteScheduler(shift=flow_shift)` — Sana's own name mapping `flow_shift → shift` |
| diffusers `FlowMatchEulerDiscreteScheduler` (our scheduler class, venv 0.42.1) | `scheduling_flow_match_euler_discrete.py:133` | `shift` | ours: **effective 1.0** | identical formula on descending base grid `{1.0 … 0.001}` |
| diffusers `DPMSolverMultistepScheduler` (class in the HF repo's `scheduler/scheduler_config.json`) | `scheduling_dpmsolver_multistep.py:468` | `flow_shift` | **8.0** (HF config) | identical formula under `use_flow_sigmas`; this is the *end-user inference* schedule |

Consequences for `doc/SANA_VIDEO_DEBUG.md`:

1. The doc's suspect #2 ("`flow_shift: 8.0` silently dropped") is **confirmed but corrected**: the
   *training* schedule the checkpoint was trained with is `shift = 3.0`, not 8.0. 8.0 belongs to the
   diffusers **DPMS inference** config, 7.0 to Sana's own validation sampler. Our effective training
   shift is 1.0 because `flow_shift` is not a `FlowMatchEulerDiscreteScheduler.__init__` kwarg (it is
   swallowed by `**kwargs`) — a *name* trap, not a semantics difference.
2. Base-grid convention differs harmlessly: official training grid is
   `σ ∈ {0, 0.001, …, 0.999}` (ascending; `t=0` is fully clean), diffusers grid is
   `σ ∈ {1.0, 0.999, …, 0.001}` (descending). One-step endpoint offset only; `σ=0` and `σ=1` are fixed
   points of the reparameterization, so interior values coincide exactly when the same `s` is used.
   **Building our `TrainFlowMatchEulerDiscreteScheduler` with `shift=3.0` reproduces the official
   composite (density → index → shifted grid → σ for both noising and model-t) modulo that offset.**

## Disagreement list: official vs our `train_sana.py` path

Each row: official evidence (this directory, at the pinned commit) vs ours (repo file:line as read in
`doc/SANA_VIDEO_DEBUG.md`). Severity: 💥 breaks training / 🎯 corrupts slowly / 📝 context.

| # | area | official | ours | severity |
|---|---|---|---|---|
| D1 | VAE latents | `WanVAE_.encode` returns `(mu − mean)/std` with hardcoded 16-channel mean/std **inside the wrapper** (`vae_wan_encode.py`); deterministic mode — posterior `log_var` is computed but **never sampled**; no `scaling_factor` concept at all | `latent_dist.sample()` (stochastic) then `* vae.config.scaling_factor` → `AttributeError` on `AutoencoderKLWan`; `latents_mean/std` never applied anywhere | 💥 + 🎯 (if patched naively: un-normalized **and** noisier targets) |
| D2 | shift | training `flow_shift: 3.0`, applied to the grid feeding both noising and model-t (`timestep_shift_and_loss.py`) | `flow_shift` from HF config dropped by `from_config`; effective `shift=1.0` | 🎯 |
| D3 | dtypes / master weights | FSDP `FSDP_USE_ORIG_PARAMS=true` + `FSDP_{REDUCE_SCATTER,ALL_GATHER,OPTIMIZER_STATE}_PRECISION=fp32`, model built fp32, compute bf16 via `Accelerator(mixed_precision="bf16")`; latents/noise **fp32** (VAE fp32 → `z.to(images.dtype)==fp32`, `randn_like` fp32); model timestep `.long()`-truncated 0…999 (`optimizer_dtype_setup.py`, `train_step.py`) | transformer+params bf16, no fp32 masters; `randn_like(bf16 latents)` → bf16 noise; σ cast to bf16 in `scale_noise`; `target = noise − z` in bf16; float timesteps 1…1000 | 🎯 |
| D4 | VAE precision | `vae.weight_dtype: float32` (`config_*.yaml`) | the "video VAE must stay float32" lines are **commented out** (`sana_training_model.py:239,245-246`) | 🎯 (suspect #4 confirmed) |
| D4b | VAE precision — load-time rounding (harness finding, bd 2up.3) | official loads the Wan VAE fp32 from the source checkpoint | even with `--sana_video_vae_dtype fp32`, `_load_sana_pipeline` loads the whole pipeline (incl. VAE; port-stored **F32**) through `torch_dtype=bfloat16`, and the fp32 flag's `.to(fp32)` upcast cannot undo that rounding → VAE mu diverged maxdiff 0.019 vs true-fp32. **Fixed**: the flag now re-loads `AutoencoderKLWan` from `subfolder="vae"` in fp32. Same class of issue affects the transformer (port F32 → ED bf16 masters = D3, unchanged by design) | 🎯→✅ fixed harness-side 2026-11-02 |
| D5 | text encode | `padding="max_length"` to `num_chi_tokens + 300 − 2` (CHI **is set** in the video yaml), then `select_index = [0] + range(−299, 0)`; text encoder bf16 **unquantized**; **no prompt lowercasing** anywhere on the official video path (`text_encoder_gemma.py`) | `padding="longest"`, no `select_index`, no CHI arg exists (CHI config dead), Gemma int4 via `te_quantization`, prompts **lowercased** (`sana_text_encoder.py:89`) | 🎯 for CHI distribution; doc §4's "matches for non-CHI" only holds at exactly-300 fixed padding |
| D6 | null/uncond | in-model `CaptionEmbedder.token_drop`, `p = class_dropout_prob = 0.1`; null row = **learned `y_embedding` buffer overwritten with the precomputed `""` embed** — note the null embed is NOT `select_index`-cropped (full 300-token padded embed); mask untouched by drop | in-loop Bernoulli(`cond_dropout=0.1`) rate matches; replaces embed row with per-step re-encoded `""`, right-padded, **mask=False**; different null vector | 📝/🎯 (mechanism + vector differ even at equal rate) — **resolved by `--sana_cond_dropout y_buffer` (bd awj): trainable `sana_y_embedding` buffer, mask untouched |
| D7 | timestep density | logit-normal `u = sigmoid(N(0, logit_std=1.0))` on CPU → `(u·1000).long()` (can hit 0 ⇒ clean sample); independent per batch of bs=1 | stratified `sigmoid(randn·1.2)` (α=1.2 ≠ 1.0), `clamp(0,999)` (never hits σ=0…1 endpoints identically), drawn per **nibble**, buffered/refill per effective batch | 🎯 mild |
| D8 | optimizer/clip/lr | AdamW `lr 5e-5, betas (0.9,0.999), eps 1e-10, wd 0`, constant schedule + 500 warmup, `accelerator.clip_grad_norm_(…, 0.1)` **every** synced step; EMA skipped under FSDP (warning); optimizer states fp32 (env) | `optimizer-adamw8bit.json` referenced but **missing** → 💥 `FileNotFoundError` at startup (suspect #5, ED-side); `lr 1e-4`; grad clip supported via `--clip_grad_norm` but unset/off in the video json; bf16 EMA shadows | 💥/🎯 |
| D9 | training distribution | **joint image-video training**: every `joint_training_interval: 10`-th global step trains an image batch (bs 4) from a second dataloader; video bs=1; captions sampled 95% external `_Qwen2.5-VL` / 5% `prompt`; `resample_fps: false`, 81 frames, `ASPECT_RATIO_VIDEO_480_MS`; motion score appended to caption by the dataset as `" motion score: {int(unimatch_avg·16/fps)}."` (fps hard-wired 16 — `text_encoder_gemma.py` excerpt) | video-only steps, no joint-image mode; `--video_frames/--video_fps` unwired but defaults numerically match (81/16); same suffix string format, but value is **static** `--default_motion_score 30` when caption lacks it vs official's per-sample computed score | 🎯/📝 (joint-image absence is a real training-distribution gap; suspect #6: official also hard-codes 81 in config, so ED's problem is configurability, not mismatch) |
| D10 | loss | `target = noise − x_start` (= `ε − z₀`, matches ours sign-wise); unweighted `mean_flat((out−target)²)` (`snr_loss` default False, `timestep_weight` False); `loss.mean()` per step | `target = noise − z`; unweighted MSE; nibble accumulation with divisor + `negative_loss_margin` hinge (ED-only features) | ✅ sign agrees; 📝 on reduction |
| D11 | frame selection + resize (harness stages 1–2; vendored `video_dataset_frames.py`) | imageio-pyav decode → **first `num_frames` consecutive frames** (`frame_data[:81]`; no offset, no resample, no jitter); transform order uint8 (T,H,W,C) → float (/255) → **`resize_crop_to_fill`** (scale by larger ratio, torch bilinear `align_corners=False`, edge-aligned crop) → Normalize → **float32** [-1,1] into the fp32 VAE | start **1 s into** the clip, `np.linspace` resample over `train_duration_frames` with **±20 % interior time jitter**, **triangular random** aspect trim, **cv2.INTER_LINEAR on uint8** (stretch to bucket), normalize to float in collate | 🎯 (model sees temporally shifted, jitter-sampled, aspect-distorted fp32-rounded pixels — a real data-distribution difference vs official, measurable at stages 1–2) |

## Verdicts on the ranked suspects (`doc/SANA_VIDEO_DEBUG.md` TL;DR)

| suspect | verdict |
|---|---|
| 1. Wan latent normalization missing; `scaling_factor` nonexistent | **CONFIRMED**, and stronger than documented: official normalization is *inside* the Wan VAE wrapper (16-channel mean/std vendored above) and official uses the **mode**, never a posterior sample — so any ED patch must apply `(μ−mean)/std` to a *sampled* latent to even match semantics |
| 2. `flow_shift 8.0` dropped → shift 1.0 | **CONFIRMED** as a divergence; **corrected**: official *training* shift is **3.0** (7.0/8.0 are inference-side numbers). See shift section above |
| 3. No fp32 master weights | **CONFIRMED**: official = fp32 model + fp32 optimizer states + fp32 collective precision under FSDP `use_orig_params`, bf16 compute only |
| 4. VAE dtype (fp32 lines commented out) | **CONFIRMED**: official pins `vae.weight_dtype: float32` |
| 5. Shipped video example config files broken | **CONFIRMED as ED-side breakage** (missing `optimizer-adamw8bit.json`, invalid `sample_prompts_sanavideo.json`); orthogonal to upstream, no upstream counterpart |
| 6. `--video_frames/--video_fps` unwired; `--flip_p` ignored | **PARTIALLY REFUTED as a divergence**: official *also* hard-codes 81 frames (`data.num_frames: 81`) with `resample_fps: false` and fps=16 in the dataset — ED's defaults are numerically equivalent; the motion-score **suffix mechanism matches exactly** (only the value source differs: computed vs static 30). The real gaps are configurability, the missing joint-image schedule (D9), and the missing flip (ED-only simplification, no official counterpart either way) |

## How the harness should use this directory

Stage dumps on the ED side (per `2up` acceptance criteria) must be paired with the official values above:
same Wan fp32 encode with in-wrapper normalization (stage: latents), logit-normal(0, 1.0) draws mapped
through the **shifted** σ-grid at s=3.0 feeding both `q_sample` and the model's integer-truncated
timestep (stages: timesteps, noisy latents, model t), Gemma-CHI + `select_index` embeds with
`padding="max_length"` (stages: `y`, `y_mask`), `v = ε − z₀` unweighted MSE with grad-clip 0.1 on fp32
masters (stages: target, loss). Where a stage cannot be produced exactly (e.g. CHI data layer lowercasing
differences), the comparator should flag it as a *known* disagreement from this table rather than a
pipeline bug.
