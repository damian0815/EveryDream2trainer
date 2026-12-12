# SANA video training — input-pipeline map and suspected corruption sources

> **Captured:** 2026-11-01 at commit `c5b06ba` (branch `dpo`).
> **Method:** static read-through of the SANA video training path. There is no GPU in the
> authoring environment, so nothing here is runtime-confirmed — it is a map of the code as
> written, intended as the "before" picture for a 1:1 comparison against the official
> [NVlabs/Sana `train_video_scripts`](https://github.com/NVlabs/Sana/tree/main/train_video_scripts).
> **Model under comparison:** `Efficient-Large-Model/SANA-Video_2B_480p_diffusers`
> (SANA Video 2B 480p — **not** SANA Video 2.0).
> **Library versions read against:** `diffusers` 0.42.1.
> **Tracked in beads:** `EveryDream2trainer-g12` (root cause: sana video corrupts over time)
> and `EveryDream2trainer-2up` (build the 1:1 comparison harness).
> **Verified 2026-11-01 (bd-8r0):** suspects re-assessed against vendored official code in
> `debug/sana_ref/` (NVlabs/Sana commit `890e5000edb08ffbdaab3e5b0d6fbe25a8b2b3b7`, entry point
> `train_video_scripts/train_video_ivjoint.py`, config `Sana_2000M_480px_AdamW_fsdp.yaml` =
> SANA-Video 2B 480p). Verdicts inline below; full evidence in `debug/sana_ref/README.md`
> (disagreement list D1–D10). Note: the bd-0l6 seek patch later inserted ~16 lines into
> `data/video_train_item.py` `_load_frames`; line refs into that file below are pre-patch
> (commit `c5b06ba`) anchors.

## TL;DR — ranked suspects for "corrupts over time"

> **Harness status (bd 2up.3, 2026-11-02):** the 1:1 stage-dump harness in
> `utils/stage_dump.py` + `debug/sana_ref/run_official_step.py` +
> `scripts/sana_stage_diff.py` has now measured every suspect (results table
> in §1b). Headline: shipped behavior first diverges at the DATA PIPELINE
> (stage 1, new suspect **D11** frame selection/resize), while with all parity
> flags on the first true input divergence is **stage 4 — the bf16 latents
> cast (D3)**, with the D5 text-embed shape gap next. Suspect #5 gained a
> sibling finding **D4b** (fp32-VAE flag load-rounding, fixed).

> **RESOLVED (bd g12 closed 2026-11-03, fix shipped in s78):** the corruption driver is
> **suspect #1 — the missing Wan per-channel latent normalization** (with #2's dropped
> training shift as a cluster contributor). Shipping the official parity values as the
> sana **video** defaults (`--sana_video_latent_norm wan`, `--sana_latent_sample mode`,
> `--sana_flow_shift 3.0`) is what makes runs stop collapsing; #3 and #4 are refuted as
> drivers (see §7 for the evidence matrix and the bf16-VAE default decision).

1. **Wan VAE latent normalization is missing entirely** (`latents_mean` / `latents_std` never
   applied), and `vae.config.scaling_factor` does not exist on `AutoencoderKLWan`.
   → **CONFIRMED, and stronger than documented** (D1): official `WanVAE_.encode` normalizes
   *inside the wrapper* — returns `(mu − mean)/std` with hardcoded 16-channel stats — and uses
   the deterministic posterior **mode**, never a sample. ED samples *and* skips normalization,
   so any patch must fix both.
   → **CONFIRMED AS THE CORRUPTION DRIVER** (bd g12, closed 2026-11-03). Mechanism: training
   fed raw posterior samples while inference (`SanaVideoPipeline`) starts from unit-variance
   `randn` and *un-normalizes before decode* (`latents = latents / (1/std) + mean`,
   `diffusers/pipelines/sana_video/pipeline_sana_video.py:994-1008`). The objective stays
   self-consistent (so loss / grad norm / param drift all look healthy), but the sampler hands
   the model latents in a space it never trained in and then multiplies the result out by
   `std` — hence "loss fine, samples collapse into per-channel mosaic + color banding" from
   gs199 (g12.1). **Fixed by default in s78** (`wan` + `mode`, video-scoped).
2. **`flow_shift: 8.0` from the model's scheduler config is silently dropped** — training runs
   at `shift = 1.0`.
   → **CONFIRMED as a divergence, but corrected** (D2): 8.0 is the HF repo's *DPMS inference*
   config and 7.0 is Sana's *validation* sampler; the official **training** shift in
   `train_video_ivjoint` is **3.0** (`scheduler.flow_shift`, applied to the base grid feeding
   both noising and the model timestep). All sites use the same
   `σ' = s·σ/(1+(s−1)·σ)` reparameterization — it is a *name* trap (`flow_shift` swallowed by
   `**kwargs`), not a semantics difference.
   → **CONFIRMED as a cluster contributor** (bd g12): it was flipped *with* D1 in every clean
   run (g12.6/g12.8) and never ablated alone, so it ships in the parity bundle rather than being
   individually proven necessary. **Fixed by default in s78** (3.0, video-gated — image mode
   keeps the shipped grid; the stable g12.1 image control ran at 1.0).
3. **No fp32 master weights.** Transformer params, noise, sigmas and the loss target are all
   bf16; optimizer updates are applied in place to bf16 parameters.
   → **CONFIRMED** (D3): official = fp32 model build + FSDP `use_orig_params` with fp32
   reduce/all-gather/optimizer precision, bf16 *compute* only; latents and noise are fp32 and
   the model timestep is `.long()`-truncated 0…999.
   → **REFUTED as the corruption driver** (bd g12.1/g12.6): the *same* bf16-master pipeline is
   present in the stable image control and in the clean parity runs, and g12.1's traces show no
   loss creep, no nonfinite, and smooth sub-0.02 % param drift while the samples collapsed. It is
   a real precision gap against official (harness stage 4 is the first true input divergence),
   but it is not what breaks training. Unchanged by design; still open as a fidelity item.
4. **VAE dtype handling is wrong** — the code documenting "video mode VAE must stay float32"
   has those lines commented out, so the Wan VAE runs in bf16.
   → **CONFIRMED** (D4): official pins `vae.weight_dtype: float32` in the training config.
   → **g12.7 follow-up (2026-11-02):** the *runtime* fix (`--sana_video_vae_dtype fp32`)
   was itself silently degraded under the shipped config: quantized loading
   (`te_quantization: int4`) uses `device_map`, whose dispatch hooks made the reload guard
   skip with a one-line warning — so no training probe had ever actually run the fp32 VAE
   (g12.4's trace overlays g12.1's within noise, proving the skip). `_ensure_video_vae_fp32`
   now rebuilds the VAE undispatched in fp32 on the dispatched VAE's device for any load
   regime, and a non-honorable failure raises instead of leaving bf16 in place.
   → **REFUTED as driver AND as rescuer** (bd g12.6/g12.8/g12.4r2): g12.6 was clean at **bf16**
   with the parity flags; g12.8 added a true fp32 VAE and was statistically identical; g12.4 run 2
   ran **fp32 alone** on the broken pipeline and still collapsed at gs199. fp32 is therefore a
   correctness/officialness option, not a fix — cost measured at ~0 VRAM (22.6 vs 22.5 GiB).
   **Decision (2026-11-03): the shipped default stays `bf16`**; `fp32` remains selectable and must
   keep working (g12.7's raise-instead-of-skip contract and its CPU tests guard that).
5. **Config files shipped with the video example are broken** — `optimizer-adamw8bit.json` is
   missing from the repo root and `sample_prompts_sanavideo.json` is not valid JSON.
   → **CONFIRMED as ED-side breakage** (D8): no upstream counterpart; startup `FileNotFoundError`.
   → **FIXED before s78** (already repaired in the repo: `train_sana_video.json` now points at the
   existing `optimizer-1e-4.json`, and `sample_prompts_sanavideo.json` parses; both are asserted by
   `test/test_sana_video_compare_flags.py`). Not implicated in the corruption — g12.1 ran the
   repaired config.
6. **`--video_frames` / `--video_fps` do not reach the dataset** (frame count is hard-coded),
   and `--flip_p` is silently ignored for video.
   → **PARTIALLY REFUTED as a divergence** (D9): official *also* hard-codes `num_frames: 81`
   with `resample_fps: false` and fps 16 in the dataset, and the official video transform has
   **no flip either** — ED's defaults are numerically equivalent and flip parity holds. The
   motion-score suffix *mechanism/format matches exactly*; only the value source differs
   (official computes per-sample unimatch flow vs ED's static `--default_motion_score 30`).
   The real gaps are configurability and item 7 below.
   → **REFUTED as the corruption driver** (bd g12.6/g12.8): the clean parity runs used the shipped
   `--sana_harness_video_frames ed` path (only norm/mode/shift were flipped), so the frame
   selection/resize difference from official (harness suspect **D11**, the *first* divergence in
   the shipped-vs-official cross-diff) is a domain/fidelity gap, not what collapsed training.
   Configurability (`--video_frames`/`--video_fps` not reaching the dataset) remains open.
7. **(missed originally; added from D9) No joint image-video training.** Official video training
   interleaves an **image batch every `joint_training_interval: 10`-th global step** (second
   dataloader, image bs=4, video bs=1). ED trains video-only — a real training-distribution gap
   that is easy to overlook because it is not a code-level dtype/normalization issue.
   → **OPEN / NOT IMPLICATED** (bd g12): the clean parity runs trained video-only, so the missing
   joint image batch is not required to stop the collapse. Still a real training-distribution gap
   vs official; not addressed by s78.

Sections 1–6 below are the detail behind this list; **§7 records the resolution** (root cause,
evidence matrix, shipped defaults, and what is still untested).

---

## 1. Entry-point flow (frames → latents → noisy → transformer → loss)

**Pipeline per training step** (`train_sana.py:484` `train_sana_step`):

1. **Data**: `EveryDreamBatch` yields `full_batch["image"]` of shape **(B, C=3, F, H, W),
   float32, range [-1,1]**.
   - `VideoTrainItem.hydrate()` decodes via PyAV to `(F,H,W,C)` uint8
     (`data/video_train_item.py:272-308`), stored raw
     (`data/every_dream.py:259-261`: `example["image"] = image_train_tmp.frames.copy()`).
   - Normalization (`data/every_dream.py:184-187`):
     ```python
     frames_pt = torch.from_numpy(frames_np).float() / 127.5 - 1.0
     frames_pt = frames_pt.permute(3, 0, 1, 2)   # (F,H,W,C) -> (C,F,H,W)
     ```
   - Collate: `torch.stack(images).to(memory_format=contiguous).float()` → `(B,3,F,H,W)`
     (`data/every_dream.py:586-587`).

2. **VAE encode**: `train_sana.py:533-538` → `_encode_latents` (`train_sana.py:421-456`):
   ```python
   encoded = model.vae.encode(images.to(device, dtype=vae_dtype))          # :454
   latents = encoded.latent if hasattr(encoded,"latent") else encoded.latent_dist.sample()  # :455
   return latents.to(model.dtype) * model.vae.config.scaling_factor        # :456
   ```
   - `AutoencoderKLWan` output has no `.latent` → `latent_dist.sample()` (stochastic, uses full
     mean+std).
   - Latent shape: **(B, 16, F_lat, H/8, W/8)** with `F_lat = (F-1)//4 + 1`
     (`autoencoder_kl_wan.py:1150-1158`, temporal chunked encode 1+4-frame pattern).
   - ⚠️ `:456` raises `AttributeError` for the video VAE — see §5.

3. **Noise (full-batch scope)**: `train_sana.py:542` `noise_full = torch.randn_like(clean_latents)`
   → **noise is bf16-quantized** (same dtype as latents). Optional Hungarian match `:543-550`.
   Both sliced per-nibble via `_subdivide_batch_part` (`core/step.py:566-572`, dim-0 slicing,
   works on 5D).

4. **Timestep sampling**: `_draw_stratified_timesteps` (`train_sana.py:949-993`):
   - With `timesteps_multirank_stratified` (video json sets true):
     `get_multirank_stratified_random_timesteps` (`core/loss.py:1119-1169`); for **lognormal**:
     `sigmas = sigmoid(randn*alpha)` (`:1145-1149`), `t = (sigmas*1000).long().clamp(0,999)`
     (`:1161-1164`), shuffled. Buffer refilled in effective-batch chunks
     (`train_sana.py:967-986`), reset each epoch (`:1072`).
   - Index→value mapping: `TrainFlowMatchEulerDiscreteScheduler.get_shifted_timesteps`
     (`core/flow_match_model.py:56-66`) reverses indices into the scheduler's `self.timesteps`
     (1000→1) and returns **float timestep values in [1,1000]**.
   - ⚠️ **shift is lost** — see §3.
   - Timesteps are drawn **per nibble** (in `nibble_loss_fn`, `train_sana.py:710`), not per full
     batch. Per-item `timesteps_range` is carried through the data pipeline but **never consumed
     on the SANA path** (no reference in `train_sana.py` / `core/loss_sana.py`).

5. **Noising + forward** (`core/loss_sana.py:105-133`):
   ```python
   noisy_z = noise_scheduler.add_noise(z, noise, timesteps)   # :111 → FlowMatchEuler scale_noise
   # scale_noise: sigma = sigmas[step_indices]; sample = sigma*noise + (1-sigma)*sample
   #   (scheduling_flow_match_euler_discrete.py — sigmas cast to sample.dtype = bf16)
   with torch.autocast('cuda', dtype=torch.bfloat16):         # :118 — hardcoded, unconditional
       model_pred = transformer(hidden_states=noisy_z, encoder_hidden_states=y,
                                timestep=timesteps, encoder_attention_mask=y_mask).sample  # :119-124
   target = noise - z                                          # :129  (v = ε − z₀)
   loss_full = F.mse_loss(model_pred.float(), target.float(), reduction='none')  # :132
   ```
   - **No SNR/loss weighting** — plain unweighted MSE.
   - Transformer inputs: no `attention_mask` (self-attn), no `guidance` (distilled-guidance
     embedding unused).

6. **Patchify / RoPE inside `SanaVideoTransformer3DModel.forward`** (diffusers
   `transformer_sana_video.py:641-666`):
   - `patch_size = (1,2,2)` (`:520`), `patch_embedding = nn.Conv3d(in_ch, dim, kernel=patch_size,
     stride=patch_size)` (`:536`); tokens = `flatten(2).transpose(1,2)`.
   - RoPE: `WanRotaryPosEmbed` over (post-patch F,H,W) (`:535`, `:648`); no separate temporal
     packing — latent frames map 1:1 to token-frame dim (p_t=1).
   - `timestep.flatten()` → `time_embed(..., batch_size=B)` → reshaped `(B,1,D)` (`:658-663`).
   - `encoder_attention_mask` (B,N) → additive bias `(1-mask)*-10000.0` unsqueezed (`:637-639`).
   - Un-patchify returns `(B, C, F, H, W)` (`:709-714`).

7. **Loss post-processing** (`train_sana.py:729-739`): `loss_1d = loss_full.mean(dim=1..)`;
   negative-loss hinge with `args.negative_loss_margin` (`:736-738`), `* loss_scale.abs()`
   (`:739`). Accumulation: `loss_mean = loss_1d.sum()/divisor`, divisor =
   `desired_effective_batch_size` only if `--loss_mean_over_full_effective_batch` else **1**
   (`core/step.py:117-121`). Backward inside `torch.amp.autocast('cuda', enabled=args.amp,
   dtype=bfloat16)` (`core/step.py:109,164,175`), then `sync_ddp_gradients` +
   `ed_optimizer.step_optimizer` (`core/step.py:189-197`).

### 1a. Comparison-harness stage keys (bd 2up.3 — keep this list in sync with `utils/stage_dump.Stage`)

The harness dumps these ten string stage ids as `NN_<stage>[_sub]_KKKK.pt` +
JSON sidecars (shape/dtype/device/mean/std/min/max/step/extra) under
`<--debug_dump_dir>/ours`; RNG-neutral, zero cost when the flag is unset:

| stage id | dumped from | subs |
|---|---|---|
| `frames_pyav` | `data/video_train_item.py::_load_frames[_official]` (dataloader worker) | — |
| `frames_normalized` | `data/every_dream.py` collate | — |
| `vae_encode_raw` | `train_sana.py::_encode_latents` (pre-normalization mu/sample) | — |
| `latents_scaled` | `train_sana.py::_encode_latents` (post norm/scale, feeds noising) | — |
| `noise` | `train_sana.py::train_sana_step` (post-Hungarian if enabled) | — |
| `timesteps_sigma` | `train_sana.py` (drawn t + `get_sigmas_for_timesteps`) | `t`, `sigma` |
| `noisy_latents` | `core/loss_sana.py::compute_sana_loss` | — |
| `prompt_embeds` | `train_sana.py` (y + mask; sidecar records `captions`) | `mask` |
| `model_pred` | `core/loss_sana.py::compute_sana_loss` | — |
| `loss_target` | `core/loss_sana.py::compute_sana_loss` (target + per-element loss) | `loss` |

Official side: `debug/sana_ref/run_official_step.py` reconstructs the official
`train_video_ivjoint` per-step inputs from the vendored excerpts and emits the
identical keys under `<dump-dir>/official`. Comparator: `scripts/sana_stage_diff.py`
(tolerance policy: 1e-5 same-dtype fp32 / 1e-2 bf16 / exact int; **cross-dtype rows
are divergent by themselves**, numeric diff still reported; names the first
divergent stage with candidate explanations from §6/D-rows).

Determinism flags (all default = shipped behavior): `--sana_harness_video_frames
official` (first-N-consecutive-frame decode + official float fill-crop; ED
index `i` in `--sana_fixed_timesteps i` maps to official ascending-grid index
`i+1`), `--sana_harness_noise_seed S` (noise from a dedicated seeded generator
so the runner's `--noise-seed S` reproduces the draw), plus the 2up.2 flag set
(`--sana_video_latent_norm wan --sana_flow_shift 3.0 --sana_video_vae_dtype
fp32 --sana_latent_sample mode --cond_dropout 0 --te_quantization none`).

### 1b. Harness cross-diff results (harness04, 2026-11-02, bd 2up.3)

Setup: ephemeral box (RTX PRO 4500 Blackwell, torch 2.11.0+cu130, diffusers
0.42.0, system python). One clip (`The color of pomegranates_0168_0001.mp4`,
992×720), its real tile caption (+` motion score: 1.` suffix from the tile
json), bucket pinned to 512×768, bs=1, step 0, seed 0; ED fixed-timestep index
400 ↔ official index 401 (σ′=0.6675915 both sides, verified bit-equal),
harness noise seed 123. Official side: `debug/sana_ref/run_official_step.py`.

**Shipped behavior vs official — first divergent stage: `frames_pyav`** (max
|Δ| 251, mean 53.4 — completely different frame windows; D11). Every stage
downstream diverges in consequence; step-0 loss 0.91 vs official 0.0719.

**Official-matched flags vs official (all 2up.2/2up.3 parity flags on):**

| stage | result | reading |
|---|---|---|
| frames_pyav | **bit-identical** | av `container.decode` == imageio-pyav decode |
| frames_normalized | **bit-identical** | only after two harness fixes: collate must pass already-normalized parity frames through un-re-rounded, AND the runner must compute the resize with `set_num_threads(1)` — torch's CPU bilinear resize shifts results by 1 ulp between 1 and 24 threads, and DataLoader workers pin to 1 |
| vae_encode_raw | TF32 **on**: maxdiff 7e-3; TF32 **off** (`--sana_harness_no_tf32` + runner `--no-tf32`): maxdiff **4.3e-6** → match | with bit-equal fp32 inputs + fp32 weights this residual is per-process cuDNN algo-selection noise, **not** a pipeline difference. Parity tables must run the no-tf32 pair |
| latents_scaled | **first true divergence: CROSS-DTYPE bf16 vs fp32** | ED casts latents to `model.dtype` before noising (`_encode_latents`); official feeds fp32 latents (D3). Numeric diff = bf16 rounding only (maxdiff < bf16 ulp) |
| noise | CROSS-DTYPE bf16 vs fp32; maxdiff = exactly one bf16 ulp (0.0156) | seeded generators (123) produce the same normals; dtype gap is the finding (D3), draws match |
| timesteps_sigma [sigma] | **match** | shift 3.0 rebuild + ED-index-i ↔ official-index-i+1 parity confirmed empirically; the "endpoint offset" worry (≤1e-3) did not materialize for interior indices |
| timesteps_sigma [t] | CROSS-DTYPE f32 vs i64, |Δ| = 0.591 | official model timestep is `.long()`-truncated σ′·1000 (667); ED feeds the unrounded float (667.59) — D3/D7 detail now measured |
| noisy_latents | CROSS-DTYPE bf16 vs fp32 | downstream of the stage-4 cast (D3) |
| prompt_embeds | **shape mismatch: 237 vs 300 tokens** | D5 exactly as statically read: ED pads longest + lowercases + no select_index; official pads chi(208 tokens)+300−2=506 then keeps BOS + last 299 |
| model_pred | maxdiff 0.117 mean 0.0109 (bf16/bf16) | conditional on divergent stage 7/8 inputs; ED transformer weights are also bf16-rounded from the F32 port checkpoint (D3) |
| loss_target / loss | cross-dtype / maxdiff 0.355 | sign convention matches (D10 ✅); upstream dtype+input gaps propagate |

**Conclusion (one sentence):** with every 2up.2/2up.3 parity flag on and the
data path pinned bit-identical, the first stage where the model inputs
actually diverge is **stage 4 `latents_scaled`: ED's bf16 cast of latents
before noising** (official feeds fp32) — i.e. D3 dtype policy, not
normalization (D1 is fully fixed by `--sana_video_latent_norm wan` +
`mode`), not the schedule (shift/index parity matches bit-exactly), with the
text-conditioning **shape** mismatch (D5) the next independent divergence.

> **Read this conclusion as a precision statement, not a causation statement (bd g12,
> 2026-11-03).** The harness answers "which stage's tensors differ", and with the data path
> pinned bit-identical the *first* difference is the stage-4 bf16 cast (D3). Training A/B runs
> then establish what actually breaks: the D3 cast is present in the stable image control and in
> the clean parity runs, so it is **not** the corruption driver — the driver is D1 (missing Wan
> latent normalization, fixed by `wan` + `mode` — exactly what this sentence excluded) with D2 as
> cluster contributor. See §7.

**Harness-caused fixes/finding:**
- **D4b** — `--sana_video_vae_dtype fp32` was broken as shipped in 2up.2:
  the pipeline loads the F32-stored VAE through `torch_dtype=bfloat16` and an
  upcast cannot undo that rounding; the flag now re-loads `AutoencoderKLWan`
  from `subfolder="vae"` in true fp32 (stage-3 maxdiff 0.019 → 0.007; with the
  no-tf32 pair the remainder drops to 4.3e-6 = pure cuDNN algo noise).
- Official-parity mode returns already-normalized float frames and collate
  passes them through (rounding path made stage 2 bit-exact).
- torch CPU bilinear resize is **thread-count dependent** (1 ulp); runner pins
  `set_num_threads(1)` to match DataLoader-worker arithmetic.
- One-step loss magnitude check: shipped 0.91 vs official-matched 0.072 vs
  official 0.0719 — the 2up.2 flag bundle recovers ~92 % of the objective
  mismatch on this clip, before any optimizer-side (D3/D8) or text-side (D5)
  changes.

---

## 2. `train_sana_video.json` defaults and how `train_sana.py` consumes them

`train_sana_video.json` (26 lines, complete):

| key | value | consumption |
|---|---|---|
| `model_id` | `Efficient-Large-Model/SANA-Video_2B_480p_diffusers` | `load_sana_model` → `SanaVideoPipeline.from_pretrained(..., torch_dtype=torch.bfloat16)` (`model/sana_training_model.py:241,350-351,394`) |
| `is_video` | true | selects `SanaVideoPipeline`/`SanaVideoTransformer3DModel` (`sana_training_model.py:350-351`); forces single `--resolution` (`train_sana.py:164-168`); motion-score injection (`train_sana.py:399`); debug frame dump (`train_sana.py:410-412`); passed to SampleGenerator (`train_sana.py:1453`) |
| `project_name`/`logdir`/`log_step` | sana_video_v1 / logs / 1 | logging |
| `data_root` | `data/b5_vids` | `resolve_image_source_items(..., vae_resize_factor=32)` (`train_sana.py:383`) |
| `resolution` | 640 | **default is `[512]`** (`utils/train_args.py:213`); 640 → `ASPECTS_640` buckets (`data/aspects.py:217-233`); per-video nearest-aspect bucket chosen in `_compute_resolution_options` (`data/dataset.py:557-574`) |
| `batch_size` | 2 | data batch (`train_sana.py:386-392`); default 2 (`train_args.py:70`) |
| `forward_slice_size` | 1 | per-resolution broadcast (`train_sana.py:190-192`); VAE/text/transformer forward slice |
| `max_backward_slice_size` | 2 | backward trigger (`core/step.py:162-176`) |
| `optimizer_batch_size` | 2 | → `initial`/`final_batch_size` (`train_sana.py:171-178`) → `choose_effective_batch_size` |
| `lr` | 1e-4 | default `None` (`train_args.py:164`); consumed by `EveryDreamOptimizer` |
| `max_epochs` | 20 | loop |
| `save_every` | 1000000000 | effectively disables periodic saves (`train_sana.py:1145`) |
| `optimizer_config` | **`optimizer-adamw8bit.json`** | ⚠️ **this file does not exist in the repo root** (only `optimizer-1e-*.json`, `optimizer.json`, `optimizerSD21.json`, `optimizer_dadapt.json`, `optimizer_component_lr_*.json`). `train_sana.py:1390-1394` raises `FileNotFoundError` at startup |
| `unet_freeze_regex` | `"freeze .*; unfreeze attn[12].to_[qk].*"` | `EveryDreamOptimizer` (`optimizer/optimizers.py:232,1335-1351`) via duck-typed `model.unet` (`sana_training_model.py:63-66`) — only q/k projections of attn blocks get trained; **only trainable params get grads** |
| `amp_without_grad_scaler` | true | moot here: bf16 params already force `use_grad_scaler=False` (`optimizers.py:192-194`; json only matters at `:199-201`) |
| `seed` | -1 | → random `randint(0, 2**30)` at parse (`train_args.py:537-538`), then `set_seed` (`train_sana.py:1316`) |
| `timesteps_multirank_stratified` | true (default false, `train_args.py:257`) | enables stratified path (`train_sana.py:967`) |
| `..._distribution` | lognormal (default beta) | `sigmoid(randn * alpha)` (`core/loss.py:1145-1149`) |
| `..._alpha` | 1.2 (default 1.5, `train_args.py:266`) | lognormal std |
| `cond_dropout` | 0.1 (default 0.04, `train_args.py:89`) | stamped onto items (`resolve_items.py:147-148`), applied per-sample in nibble (`train_sana.py:677-693`) |
| `te_quantization` | int4 (default none) | `BitsAndBytesConfig(load_in_4bit=True)` for Gemma; **transformer still bf16**; `device_map="balanced"` (`sana_training_model.py:366-391`) |
| `sample_prompts` | `sample_prompts_sanavideo.json` | ⚠️ **that file is invalid JSON**: `"prompt": ,` (line 11, verified `json.decoder.JSONDecodeError`). SampleGenerator load will fail |

**Video-specific args** (`train_sana.py:113-121`): `--video_frames 81`, `--video_fps 16`,
`--default_motion_score 30`.

- ⚠️ `--video_frames` / `--video_fps` are **not wired to training data**: used only for
  `SampleGenerator` (`train_sana.py:1454-1455`). The dataset hard-codes `video_frames=81`
  (`data/dataset.py:388`) and `largest_valid_frame_count(source_frames, avg_fps)` with defaults
  `native_fps=16.0, max_train_frames=81, scale_factor_temporal=4`
  (`data/video_train_item.py:47-69`, called at `data/dataset.py:551` without passing args).
- `default_motion_score` → `EveryDreamBatch` (`train_sana.py:399`) → caption suffix
  `"… motion score: 30."` if absent (`data/every_dream.py:173-174, 665-670`).

**Gradient checkpointing**: `--gradient_checkpointing` default **True** (`train_args.py:132`);
applied at `train_sana.py:1387-1388` (`model.transformer.enable_gradient_checkpointing()`);
consumed by the transformer at `transformer_sana_video.py:671-686`.

**Mixed precision**: no fp32 master weights anywhere (grep of `optimizers.py` finds none) —
optimizer updates **bf16 parameters in place**. VAE/text encoder frozen
(`sana_training_model.py:248-251`).

---

## 3. Timestep / noise sampling for flow matching

- **Forward interpolation**: `z_t = (1−σ)·z₀ + σ·ε` — `core/loss_sana.py:111` via
  `TrainFlowMatchEulerDiscreteScheduler.add_noise` → diffusers `scale_noise`:
  `sample = sigma * noise + (1.0 - sigma) * sample` (sigma broadcast over all trailing dims,
  works for 5D).
- **Target**: `v = ε − z₀` — `core/loss_sana.py:129` (`target = noise - z`). Header docstring
  `:10-19` states it identically. **Not** `z₀ − ε`.
- **Weighting**: none. Uniform MSE over all dims, mean over trailing dims
  (`train_sana.py:729-730`).
- **Sigma/timestep schedule**: `sigma = t/1000`, `t ∈ [1,1000]` from `get_shifted_timesteps`
  (`core/flow_match_model.py:56-66`). Scale of t from `num_train_timesteps=1000` (matches video
  repo scheduler config).
- ⚠️ **Shift is silently dropped**: the SANA-Video diffusers repo ships `scheduler_config.json`
  with `_class_name: DPMSolverMultistepScheduler`, `use_flow_sigmas: true`, **`flow_shift: 8.0`**,
  `use_dynamic_shifting: false` (verified from HF). `load_sana_model` does
  `TrainFlowMatchEulerDiscreteScheduler.from_config(pipe.scheduler.config)`
  (`sana_training_model.py:254`). `flow_shift` is **not a kwarg** of
  `FlowMatchEulerDiscreteScheduler.__init__` (`scheduling_flow_match_euler_discrete.py:92-108`,
  `shift: float = 1.0`). Verified in the repo venv: built scheduler has `shift = 1.0`,
  `use_dynamic_shifting = False`, timesteps linear 1000→1. **Training therefore runs unshifted
  (shift=1.0).** No resolution-dependent mu shift either (`use_dynamic_shifting` false; dynamic
  shifting only injected for the *inference* subclass, `core/flow_match_model.py:102-110`).
  - **Verdict (D2, corrected 2026-11-01):** the divergence is real but the target value is
    **3.0, not 8.0** — official *training* (`Sana_2000M_480px_AdamW_fsdp.yaml`
    `scheduler.flow_shift: 3.0`) shifts the base grid feeding both `q_sample` and the model
    timestep (`timestep_map = σ'·1000`); 8.0 is the HF repo's DPMS **inference** config and 7.0
    Sana's DPMS **validation** sampler. Matching the checkpoint's *training* schedule means
    `shift=3.0`; `from_config` semantics unchanged (the name `flow_shift` is still swallowed by
    `**kwargs`). All five "shift" sites verified to implement the same
    `σ' = s·σ/(1+(s−1)·σ)` reparameterization (`debug/sana_ref/timestep_shift_and_loss.py`).
  - **Verdict (D2, resolution 2026-11-03):** **FIXED by default in s78** — `--sana_flow_shift`
    resolves to **3.0** in sana VIDEO mode via the `_setup_sana_args` gate (no image-mode change:
    the stable g12.1 image control trains unshifted, and `load_sana_model` applies the flag without
    an `is_video` test, which is why the gate lives in arg setup rather than in argparse).
    Reproduce the old unshifted video grid with `--sana_flow_shift 1.0`.
- **Density mismatch (D7):** official draws `u = sigmoid(N(0, 1.0))` per bs=1 batch on CPU and
  `(u·1000).long()` **can hit index 0** (fully clean sample); ED's stratified path uses
  `sigmoid(randn·1.2)` (α=1.2 ≠ official 1.0, `train_sana_video.json`), clamps to 0…999, and
  draws/consumes per nibble with an effective-batch buffer. Mild, but a real distribution
  difference for the comparator (§6 item 16).
- **Timestep index→sigma lookup inside `scale_noise`** uses `index_for_timestep` exact match and
  `sigmas.to(sample.dtype)` → **σ quantized to bf16**.

---

## 4. Text conditioning

- **Tokenizer/encoder**: Gemma-2 via the pipeline (`tokenizer`, `text_encoder` from
  `SanaVideoPipeline.from_pretrained`) (`sana_training_model.py:256-266`); always frozen
  (`train_sana.py:139`, `sana_training_model.py:248-249`). int4 quantized in the video json.
- **Encoding**: `model/sana_text_encoder.py:16-106`:
  - `tokenizer.padding_side = "right"` (`:77`); **`padding="longest"`, `truncation=True`,
    `max_length=max_sequence_length` (300)** (`:91-98`); prompts **lowercased** (`:89`).
    - **Verdict (D5):** the lowercasing does **not** match the official video path — the pinned
      commit performs no prompt lowercasing anywhere in `train_video_ivjoint` / the video data
      layer (image preprocessing lowercases for images only). This invalidates §6 item 21's
      original "equivalent output" note: ED's `sana_text_encoder.py:89` lowercase is a real
      divergence (cached embeddings keyed on original case are unaffected, but embed vectors
      are). Official also keeps the text encoder **bf16 unquantized**; ED's video json sets
      `te_quantization: int4` — another vector-level difference.
  - `max_sequence_length` default 300 (`train_sana.py:108-109`), stored on model
    (`sana_training_model.py:263`).
  - **No `select_index` crop**: diffusers `SanaVideoPipeline.encode_prompt` pads to `max_length`
    and re-indexes `prompt_embeds[:, [0] + range(-299,0)]` (`pipeline_sana_video.py:380-390`).
    - **Verdict (D5):** "behavior matches for non-CHI cases" only holds when the actual padded
      length is exactly 300. Official video training pads with `padding="max_length"` to
      `num_chi_tokens + 300 − 2` and applies `select_index = [0] + range(−299, 0)` **always** —
      and CHI **is set** in the official video yaml (ED's `complex_human_instruction` config
      being dead, §4 below and §6, means ED embeds have neither the CHI prefix rows nor the
      crop; token-length distributions differ).
  - **`complex_human_instruction`**: supported in code (`sana_text_encoder.py:79-86`, prepends chi
    prompt and budgets `num_chi_tokens + 300 - 2`) but **there is no CLI/JSON arg named
    `complex_human_instruction`** anywhere (not in `train_args.py` or `_add_sana_args`), so
    `getattr(args, "complex_human_instruction", [])` (`sana_training_model.py:264`) is always
    `[]` → effectively dead unless added via raw namespace. Official ships CHI in the video
    training config (D5) — a gap the comparison harness must treat as a *known* disagreement.
- **Drop / uncond**: per-sample Bernoulli(`p` from item or `args.cond_dropout`)
  (`train_sana.py:677-683`); replaced with `encode_null_prompt` ("" prompt) embeds, **zero-padded
  on the right to batch length** with mask=False (`train_sana.py:685-693`). Precomputed per step
  (`train_sana.py:519-527`); `cache_path=None` so recomputed every step.
  - **Verdict (D6):** the *rate* matches (official `class_dropout_prob: 0.1`), but the
    mechanism and the vector do not: official drops **inside the model**
    (`CaptionEmbedder.token_drop`) by overwriting the row with a **precomputed `""` embed**
    (full 300-token padded embed, deliberately **not** `select_index`-cropped) and leaves the
    attention mask untouched; ED swaps in a per-step re-encoded `""` padded to batch length with
    `mask=False`. Same p, different null vector and mask semantics.
  - **Resolved (bd awj):** `--sana_cond_dropout y_buffer` implements the reference mechanism —
    a `sana_y_embedding` trainable parameter seeded from the full-width (uncropped) `""` embed,
    dropped via row-replace with the mask untouched (`core/conditioning.py`). The buffer persists
    through full-FT state dicts and a `sana_y_embedding.safetensors` sidecar for LoRA saves.
    Diffusers' `SanaTransformer2DModel` has no `y_embedder` (CaptionEmbedder was dropped in the
    port), so ED owns the buffer on the backbone module; default mode remains `reencode`.
- **Batch length handling**: for cache/JIT-embedding path, embeds are trimmed to longest actual
  token then re-padded to batch max (`_trim_to_actual_length` `train_sana.py:76-88`;
  `_pad_to_max_n` `:570-577`).
- **Embedding dtype**: `.to(device, dtype=model.dtype)` → bf16 (`train_sana.py:592`).
- Inside the transformer: `caption_projection` (PixArtAlphaTextProjection) then `caption_norm`
  (`transformer_sana_video.py:665-668`); attention mask converted to −10000 additive bias in
  hidden-states dtype (`:637-639`).

---

## 5. VAE

- **Class (video)**: `AutoencoderKLWan` (Wan2.1 VAE: z_dim=16, `scale_factor_spatial=8`,
  `scale_factor_temporal=4`, per-channel `latents_mean`/`latents_std`) — from HF
  `vae/config.json` (verified) and `SanaVideoPipeline` accepts DC/LTX/Wan VAEs
  (`pipeline_sana_video.py:27,197`).
- **Latent order**: `(B, C, F, H, W)`; `F_lat = (F−1)//4 + 1` → 81 frames → **21 latent frames**;
  spatial 8× downsample. Input expected `(B,C,F,H,W)` in [−1,1] — matches data
  (`data/every_dream.py:184-187`); this matches the official Sana snippet quoted verbatim in the
  code comment (`train_sana.py:439-450`, `B,F,C,H,W -> B,C,F,H,W`).
- ⚠️ **No per-channel latent normalization, and `scaling_factor` doesn't exist**:
  `_encode_latents` (`train_sana.py:456`) multiplies by `model.vae.config.scaling_factor`.
  `AutoencoderKLWan.__init__` has **no `scaling_factor` param**
  (`autoencoder_kl_wan.py:981-1022`) and the shipped config.json doesn't have it. Verified in the
  repo venv: `AutoencoderKLWan().config.scaling_factor` → **`AttributeError: 'FrozenDict' object
  has no attribute 'scaling_factor'`**. The Wan `latents_mean`/`latents_std` normalization (which
  the pipeline expects: decode un-normalizes via `latents = latents/std⁻¹… + mean`,
  `pipeline_sana_video.py:988-1008`) is **nowhere in the repo** (grep
  `latents_mean|latents_std`: no matches outside `.venv`). So the video path either crashes on
  first VAE encode or — with any local patch that makes it work — trains on **un-normalized
  latents**, a distribution mismatch vs the checkpoint and vs official `train_video_scripts`.
  - **Verdict (D1, confirmed & sharpened 2026-11-01):** official normalization does **not** live
    in a diffusers config — `WanVAE_.encode` applies hardcoded 16-channel `mean`/`std` **inside
    the wrapper** (`debug/sana_ref/vae_wan_encode.py`), returns the posterior **mode**
    (`reparameterize` is not on the encode path; `log_var` is computed but never sampled), and
    the official code has no `scaling_factor` concept at all. So an ED patch that only sets
    `scaling_factor = 1.0` gets both parts wrong: latents stay unnormalized *and* stay a noisy
    posterior sample. Match requires `(mu − mean)/std` **plus** `--latent_sample mode` semantics
    (or sampling *then* normalizing, which is still not official).
  - **Verdict (D1, ROOT CAUSE — bd g12 closed 2026-11-03):** the un-normalized posterior sample is
    what makes sana video training collapse. Training optimizes a self-consistent objective in the
    raw latent space, so loss/grad/drift traces stay healthy, but `SanaVideoPipeline` samples from
    unit-variance noise and un-normalizes before decode (`pipeline_sana_video.py:994-1008`, quoted
    above) — at sampling time the model sees a latent distribution it never trained on, per channel,
    with both a gain and an offset error. Result: the gs199 mosaic + color-collapse signature of
    g12.1, and clean gs199 grids in g12.6/g12.8 once `wan` + `mode` were on. **Shipped as the
    default by s78** (`--sana_video_latent_norm wan`; `mode` applied in video mode by the
    `_setup_sana_args` gate). Note the harness's stage-4 "first divergence" finding (D3 bf16 cast)
    is a *precision* result, not this causation result — see §1b caveat and §7.
- ⚠️ **VAE dtype**: docstring says "video mode… VAE must stay in float32 to avoid NaN errors with
  3D latents" (`sana_training_model.py:229-233`), but the enforcing lines are **commented out**
  (`:239`, `:245-246`: `#dtype_vae = torch.float32 if is_video else torch.bfloat16`). The whole
  pipeline is loaded `torch_dtype=torch.bfloat16` (`:241`) → **Wan VAE runs in bf16**.
  - **Verdict (D4):** CONFIRMED — official pins `vae.weight_dtype: float32`
    (`debug/sana_ref/config_sana_video_2b_480p.yaml`) and latents/noise stay fp32 into the
    transformer (D3).
  - **Verdict (D4, refuted as driver — bd g12.6/g12.8/g12.4r2):** a bf16 VAE does not cause the
    collapse and an fp32 VAE does not prevent it. **Default stays `bf16`** (user decision
    2026-11-03); `--sana_video_vae_dtype fp32` remains selectable and is guaranteed loud
    (`_ensure_video_vae_fp32`, g12.7).
- **Stochastic sampling**: `latent_dist.sample()` per step (`train_sana.py:455`) — no `mode()`
  usage; official Wan pipelines normalize the sampled latents (see above). **Verdict (D1):**
  official is deterministic **mode**, so ED's per-step posterior noise is an added variance
  source the checkpoint never saw during training. Now the video default (`mode`, gated in
  `_setup_sana_args`; `sample` remains the image behavior).
- **No VAE latent caching**: latents are re-encoded every epoch (`train_sana.py:534-538`); the
  quoted official code (`train_sana.py:446-448`) had `vae.if_cache` + `cache_key` — here the
  comment notes the difference. Text embeddings *can* be cached to disk
  (`--cache_text_embeddings`, default false; `train_sana.py:555-568,622-671`) — off in the video
  json.
- Tiling/slicing of the Wan VAE are not enabled anywhere (chunked temporal processing is internal
  to `_encode`, `autoencoder_kl_wan.py:1151-1159`).

---

## 6. Deviations, dtype casts, hacks, and corruption risks

**Crash-level / broken-as-shipped**

1. `train_sana.py:456` — `vae.config.scaling_factor` `AttributeError` for `AutoencoderKLWan`
   (verified). Video encode cannot run unpatched; and even patched to 1.0, missing
   `latents_mean`/`latents_std` normalization corrupts the target distribution (§5).
   → **CONFIRMED AS THE CORRUPTION DRIVER** (bd g12) and **FIXED by default in s78** (`wan`
   normalization; the `scaling_factor` AttributeError path was replaced by the explicit
   `video_latent_norm` branch long before this — see §5/§7).
2. `train_sana_video.json:16` → `optimizer-adamw8bit.json` **missing** from repo root →
   `FileNotFoundError` at `train_sana.py:1390-1394`.
   → **FIXED (pre-s78)**: the config now points at `optimizer-1e-4.json`, which exists; asserted by
   `test/test_sana_video_compare_flags.py::test_video_config_optimizer_file_exists`. Not a
   corruption driver (g12.1 ran the repaired config and still collapsed).
3. `sample_prompts_sanavideo.json` — invalid JSON (`"prompt": ,`), parse error verified.
   → **FIXED (pre-s78)**: parses; asserted by
   `test/test_sana_video_compare_flags.py::test_sample_prompts_sanavideo_is_valid_json`.

**Numerical drift / slow-corruption candidates**

4. **`flow_shift` dropped → training at shift 1.0** (§3) — distribution differs from the
   checkpoint's training schedule. **Verdict (D2): confirmed, corrected value 3.0** (not 8.0 —
   that is the HF *inference* DPMS config; 7.0 is Sana's DPMS *validation* sampler).
   → **CONFIRMED cluster contributor, FIXED by default in s78** (3.0 in video mode via the
   `_setup_sana_args` gate; image mode unchanged). Never ablated on its own, so it ships with D1
   rather than being individually proven necessary (bd g12.6 flipped D1+D2 together).
5. **Everything bf16 with no fp32 master weights**: transformer loaded bf16
   (`sana_training_model.py:241`, and docstring at `:229-230` claims "kept in float32 for
   numerical stability" — contradicted by code). `randn_like(clean_latents)` noise and σ are
   bf16-quantized (`train_sana.py:542`; `scale_noise` casts sigmas to sample dtype).
   `target = noise - z` computed in bf16 (`core/loss_sana.py:129`) before `.float()` in MSE
   (`:132`). EMA shadows bf16 (`train_sana.py:283-287`).
   **Verdict (D3): CONFIRMED** — official is fp32 params/masters + fp32 latents/noise
   (`randn_like` on fp32 latents, VAE fp32) + fp32 FSDP collectives/states; also official model
   timestep is integer-truncated `.long()` 0…999 vs ED's float 1…1000 (`get_shifted_timesteps`).
   Also (D8) official trains AdamW `lr 5e-5, eps 1e-10, wd 0`, constant + 500 warmup, **grad clip
   0.1 every synced step**, and **skips EMA under FSDP** — ED's video json has `lr 1e-4`, no clip
   configured, and maintains bf16 EMA shadows.
   → **REFUTED as the corruption driver** (bd g12.1/g12.6): the identical bf16-master pipeline is
   in the stable image control (g12.1) and in the clean parity runs, with no loss creep and
   nonfinite = 0 throughout the collapse. Stays open as a fidelity/quality gap vs official
   (fp32 masters + grad clip 0.1), not as a stability bug.
6. **Hardcoded `torch.autocast('cuda', dtype=torch.bfloat16)`** in the loss forward
   (`core/loss_sana.py:118`) regardless of `--amp`/param dtype; second bf16 autocast around
   backward in `core/step.py:109,164,175`.
7. DPO path assumes 4D: `dpo_bad_images.sum(dim=[1,2,3])` (`train_sana.py:792`) would mis-reduce
   5D, but video never populates `dpo_bad` (`data/every_dream.py:200` explicitly excludes video)
   — latent trap.
8. Self-Flow / teacher paths call the image transformer signature and use `patch_size` via
   `getattr(config,'patch_size',1)` (`train_sana.py:845`) but self-flow latents assume 4D
   masking; only reachable if those opt-in flags are used with video.

**Data-pipeline quirks**

9. **Frame selection is deterministic-ish with jitter**: start index "always 1s into the clip"
   (`data/video_train_item.py:198-202`, `jitter_start_index = False` hard-wired); resampling via
   `np.linspace` + ±20% frame-interval time jitter (`:204-211`). No fps retiming; `--video_fps`
   unused for decoding.
10. `--video_frames` CLI arg never reaches the dataset (hard-coded 81 in `data/dataset.py:388` and
    `largest_valid_frame_count` defaults, `data/video_train_item.py:47-52`).
11. No flip for video: `flip` property returns a dummy `_NoFlip(p=0.0)`
    (`data/video_train_item.py:124-128`) — `--flip_p` silently ignored.
12. Video bucketing bypasses aspect multi-res: `_compute_video_resolution_options` comment "videos
    don't do aspect-ratio bucketing" (`data/dataset.py:509-511`), single resolution enforced
    (`train_sana.py:164-168`), bucket-key includes `largest_valid_frame_count`
    (`data/data_loader.py:171-175`) so clips of different frame counts never mix in a batch
    (per-frame-count micro-datasets).
13. Motion score injected as plain text suffix `"motion score: 30."` on every video caption
    lacking it (`data/every_dream.py:173-174`); note default is int 30.
14. `runt_size` bookkeeping hack on dropped examples (`data/every_dream.py:556-561`); `.copy()`/
    None-out "hack to avoid memory leak" (`:260-261, 283-288`).

**Loss / conditioning misc**

15. Null-prompt embeds are re-encoded every step (`cache_path=None`, `train_sana.py:526`).
16. Timesteps drawn **per nibble** (`train_sana.py:710`) — with `forward_slice_size=1` and
    stratification buffered at effective-batch granularity, per-nibble consumption preserves the
    stratified chunk order, but coverage is per-nibble, not per-full-batch.
17. `tv.remaining_stratified_timesteps` reset only at epoch start (`train_sana.py:1072`).
18. In-place mutation risk: `y[cd_mask] = _null_y…` (`train_sana.py:692-693`) mutates
    freshly-encoded `y` (fine, fresh) **or cache-path tensors after `.to(device)` copies**
    (`:587-588` — `.to(device)` of a CPU cached tensor copies, but if a cached embedding were
    already on-device it would be mutated; dataloader workers make this unlikely).
19. `BypassSanaBlockTensor` + monkeypatched `time_embed`/`norm_out`
    (`sana_training_model.py:399-523`) — active only when `self_flow_p>0`; a `torch.Tensor`
    subclass overriding `__torch_function__` for reshape/chunk — high-risk hack if ever combined
    with video.
20. Unused import `from diffusers import AutoencoderKLWan` (`train_sana.py:30`) — vestige of an
    intended fp32-VAE handling.
21. Caption lowercasing happens at text-encode time (`sana_text_encoder.py:89`), not data time —
    cached embeddings keyed by original-case caption (`train_sana.py:561`) are fine, but note
    official repo lowercases in its own preprocessing; equivalent output.
    **Verdict (D5): REFUTED for the video path** — the pinned official commit performs **no
    prompt lowercasing anywhere** in the video training/data path (lowercasing exists only in
    image-side preprocessing). ED's `:89` lowercase is a real embedding divergence, not an
    equivalent-output quirk. Combined with `padding="longest"` (vs official `max_length` + CHI
    budget + `select_index`) and `te_quantization: int4` (vs official bf16 unquantized), §4's
    embeds sit at a different token-length distribution than official's.

**Additional divergences found during vendored verification (2026-11-01, bd-8r0)**

22. **No joint image-video training** (D9): official interleaves an image batch (bs 4) every
    `joint_training_interval: 10`-th global step; ED trains video-only. Not a dtype/normalization
    issue at all — it changes what the LoRA adapter's attn q/k weights are optimized against, and
    is invisible to the harness's video-only dumps unless the image stream is simulated.
23. **Null/uncond mechanism differs even at equal p=0.1** (D6): official `token_drop` swaps a
    precomputed full-300 `""` embed (not `select_index`-cropped) into the row and leaves the
    mask; ED re-encodes `""` per step, right-pads to batch length and sets `mask=False`. See §4.
24. **Official captions are sampled 95% external `_Qwen2.5-VL` files / 5% fixed prompt** (D9):
    ED uses the dataset caption verbatim. Relevant to the pomegranates dataset (gyb): per-tile
    VLM captions from l87 have no equivalent random-prompt mixing.
25. **Timestep endpoint coverage** (D7): official `(u·1000).long()` includes index 0 (σ→0, clean
    sample); ED's `get_shifted_timesteps` indexing yields t ∈ [1, 1000] float and never σ=0.

---

## Net 1:1-comparison priorities vs official `train_video_scripts`

Verified values below come from `debug/sana_ref/` at NVlabs/Sana `890e5000` (D-table there).

- latent normalization (`latents_mean`/`latents_std`) — missing here; official applies it
  **inside the Wan VAE wrapper** on the posterior **mode** (§5, D1) → **SHIPPED AS DEFAULT (s78)**;
  this was the corruption driver
- flow shift: official **training** value is **3.0**, not the HF inference config's 8.0; ED runs
  1.0 (§3, D2) → **SHIPPED AS DEFAULT (s78)** for video mode
- joint image-video schedule: official trains an image batch every 10th global step; ED does not
  (§6 item 22, D9) → **OPEN** (not implicated in the collapse — g12.6/g12.8 trained video-only)
- bf16 everything vs official fp32 masters + fp32 latents/noise + integer-truncated model-t
  (§6 item 5; D3/D7/D8) → **OPEN** fidelity gap; **REFUTED as the corruption driver** (g12.1/g12.6)
- text-embed distribution: official uses CHI + `padding="max_length"` + `select_index`, no
  lowercasing, bf16 unquantized Gemma (§4, D5/D6) → **OPEN** (D5 refuted for the *video* path's
  collapse; still a conditioning-distribution gap)
- fp32 VAE expectation commented out (§5, D4) → **OPEN by decision**: `bf16` stays the shipped
  default, `fp32` selectable and guaranteed loud (g12.7); **REFUTED as driver and as rescuer**
  (g12.6/g12.8/g12.4r2)
- frame-count / native-fps handling (16 fps native, 81 frames, 4× temporal snap — consistent
  between `largest_valid_frame_count` and Wan's `(F-1)/4+1`, and numerically equal to official's
  hard-coded config; ED's gap is configurability, not mismatch — §6 items 9/10, D9) →
  **OPEN** (configurability only; **REFUTED as driver**, g12.6 ran the shipped `ed` frame path)

These priorities feed the comparison-harness work tracked in `EveryDream2trainer-2up`; the
`--sana_video_latent_norm`, `--sana_flow_shift`, `--sana_video_vae_dtype`, `--sana_latent_sample`
and `--sana_fixed_timesteps` debug flags landed under `2up.2` make several of the first items
switchable for the 1:1 runs.

---

## 7. Resolution — root cause and shipped defaults (bd g12 closed 2026-11-03; fix implemented
under s78, 2026-11-04)

**Root cause.** SANA video training fed the transformer **un-normalized posterior samples**:
`_encode_latents` used `latent_dist.sample()` and, because `AutoencoderKLWan` has no
`scaling_factor`, shipped with no per-channel normalization at all (D1). The objective stayed
self-consistent — that is why loss, grad norms and param-drift traces looked healthy while the
samples collapsed (g12.1: clean to gs99, first mosaic/color damage at gs199, catastrophic by
gs299). Sampling, however, is not self-consistent with that space: `SanaVideoPipeline` starts from
unit-variance `randn` and un-normalizes before VAE decode
(`latents = latents / (1/std) + mean`, `pipeline_sana_video.py:994-1008`). The model is therefore
handed latents in the distribution it never trained in, with a per-channel gain and offset error —
which is exactly a per-channel colored mosaic, not Gaussian noise. The dropped training shift
(D2, 3.0 → ran at 1.0) is a cluster contributor in the same latent/schedule stage.

**Evidence matrix.**

| run | flags | VAE | outcome |
|---|---|---|---|
| g12.1 | shipped (none/sample/1.0) | bf16 | collapses gs199-299; loss 0.968 mean; drift +0.02 %; nonfinite 0 |
| g12.6 | `wan` + `mode` + `3.0` (+cd 0, te none) | bf16 | **clean at gs199**; loss 0.110; grad norms 26x smaller; churn ~45x less |
| g12.8 | g12.6 + true fp32 VAE | fp32 | statistically identical to g12.6 (fp32 adds nothing to stability) |
| g12.4r2 | shipped + true fp32 VAE only | fp32 | **still collapses at gs199** (fp32 cannot rescue D1) |
| g12.1 image control | shipped image path | n/a | stable (D3/shared mechanisms refuted by exclusion) |

**Shipped defaults after s78** (sana **video** mode only):

| flag | old default | new effective default | how |
|---|---|---|---|
| `--sana_video_latent_norm` | `none` | **`wan`** | flipped in argparse (only consumer is inside `if model.is_video`) |
| `--sana_latent_sample` | `sample` | **`mode`** in video, `sample` in image | `None` sentinel + `_setup_sana_args` gate |
| `--sana_flow_shift` | `None` (→ 1.0) | **`3.0`** in video, `None` in image | `None` sentinel + `_setup_sana_args` gate |
| `--sana_video_vae_dtype` | `bf16` | **`bf16`** (unchanged by decision) | `fp32` stays selectable; `_ensure_video_vae_fp32` raises rather than silently degrading (g12.7) |

`train_sana_video.json` carries no `sana_*` pins, so a flagless shipped run exercises the defaults.
To reproduce the pre-fix pipeline: `--sana_video_latent_norm none --sana_latent_sample sample
--sana_flow_shift 1.0`.

**Why image mode is untouched.** Both gated flags have image-mode consumers — `latent_sample` is
read before the `is_video` branch in `_encode_latents`, and `set_training_shift` is applied
unconditionally in `load_sana_model` — so the values are resolved in `_setup_sana_args`, where
`args.is_video` is known. Image behavior stays bit-identical to the proven-stable control.

**Still untested (deliberate).** The clean runs (g12.6/g12.8) used a lab regime
(`--te_quantization none --cond_dropout 0`) over 200 steps. The shipped production regime
(`te int4`, `cond_dropout 0.1`, bs2/obs2/fwd1/bwd2) beyond ~200 steps at the new defaults has not
been run; the user accepted g12.6/g12.8 as the demonstration on 2026-11-03, and the long-horizon
confirmation is tracked as **`EveryDream2trainer-9ue`** (discovered from `s78`, P3, not a gate on
the fix). D3 (fp32 masters/latents), D5/D6 (text conditioning), D7/D8 (density, optimizer policy)
and the missing joint image-video batch remain open fidelity gaps, none of them implicated in the
collapse.
