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

## TL;DR — ranked suspects for "corrupts over time"

1. **Wan VAE latent normalization is missing entirely** (`latents_mean` / `latents_std` never
   applied), and `vae.config.scaling_factor` does not exist on `AutoencoderKLWan`.
2. **`flow_shift: 8.0` from the model's scheduler config is silently dropped** — training runs
   at `shift = 1.0`.
3. **No fp32 master weights.** Transformer params, noise, sigmas and the loss target are all
   bf16; optimizer updates are applied in place to bf16 parameters.
4. **VAE dtype handling is wrong** — the code documenting "video mode VAE must stay float32"
   has those lines commented out, so the Wan VAE runs in bf16.
5. **Config files shipped with the video example are broken** — `optimizer-adamw8bit.json` is
   missing from the repo root and `sample_prompts_sanavideo.json` is not valid JSON.
6. **`--video_frames` / `--video_fps` do not reach the dataset** (frame count is hard-coded),
   and `--flip_p` is silently ignored for video.

Sections 1–6 below are the detail behind this list.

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
  (shift=1.0), while the model's intended schedule is shifted 8.0.** No resolution-dependent mu
  shift either (`use_dynamic_shifting` false; dynamic shifting only injected for the *inference*
  subclass, `core/flow_match_model.py:102-110`).
- **Timestep index→sigma lookup inside `scale_noise`** uses `index_for_timestep` exact match and
  `sigmas.to(sample.dtype)` → **σ quantized to bf16**.

---

## 4. Text conditioning

- **Tokenizer/encoder**: Gemma-2 via the pipeline (`tokenizer`, `text_encoder` from
  `SanaVideoPipeline.from_pretrained`) (`sana_training_model.py:256-266`); always frozen
  (`train_sana.py:139`, `sana_training_model.py:248-249`). int4 quantized in the video json.
- **Encoding**: `model/sana_text_encoder.py:16-106`:
  - `tokenizer.padding_side = "right"` (`:77`); **`padding="longest"`, `truncation=True`,
    `max_length=max_sequence_length` (300)** (`:91-98`); prompts **lowercased** (`:89`), matching
    SANA's expectation.
  - `max_sequence_length` default 300 (`train_sana.py:108-109`), stored on model
    (`sana_training_model.py:263`).
  - **No `select_index` crop**: diffusers `SanaVideoPipeline.encode_prompt` pads to `max_length`
    and re-indexes `prompt_embeds[:, [0] + range(-299,0)]` (`pipeline_sana_video.py:380-390`). For
    `max_length_all == 300` this is the identity permutation, so behavior matches for non-CHI
    cases; ED avoids the fixed-300 padding by using "longest".
  - **`complex_human_instruction`**: supported in code (`sana_text_encoder.py:79-86`, prepends chi
    prompt and budgets `num_chi_tokens + 300 - 2`) but **there is no CLI/JSON arg named
    `complex_human_instruction`** anywhere (not in `train_args.py` or `_add_sana_args`), so
    `getattr(args, "complex_human_instruction", [])` (`sana_training_model.py:264`) is always
    `[]` → effectively dead unless added via raw namespace.
- **Drop / uncond**: per-sample Bernoulli(`p` from item or `args.cond_dropout`)
  (`train_sana.py:677-683`); replaced with `encode_null_prompt` ("" prompt) embeds, **zero-padded
  on the right to batch length** with mask=False (`train_sana.py:685-693`). Precomputed per step
  (`train_sana.py:519-527`); `cache_path=None` so recomputed every step.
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
- ⚠️ **VAE dtype**: docstring says "video mode… VAE must stay in float32 to avoid NaN errors with
  3D latents" (`sana_training_model.py:229-233`), but the enforcing lines are **commented out**
  (`:239`, `:245-246`: `#dtype_vae = torch.float32 if is_video else torch.bfloat16`). The whole
  pipeline is loaded `torch_dtype=torch.bfloat16` (`:241`) → **Wan VAE runs in bf16**.
- **Stochastic sampling**: `latent_dist.sample()` per step (`train_sana.py:455`) — no `mode()`
  usage; official Wan pipelines normalize the sampled latents (see above).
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
2. `train_sana_video.json:16` → `optimizer-adamw8bit.json` **missing** from repo root →
   `FileNotFoundError` at `train_sana.py:1390-1394`.
3. `sample_prompts_sanavideo.json` — invalid JSON (`"prompt": ,`), parse error verified.

**Numerical drift / slow-corruption candidates**

4. **`flow_shift 8.0` dropped → training at shift 1.0** (§3) — timesteps/σ distribution differs
   from the checkpoint's intended schedule.
5. **Everything bf16 with no fp32 master weights**: transformer loaded bf16
   (`sana_training_model.py:241`, and docstring at `:229-230` claims "kept in float32 for
   numerical stability" — contradicted by code). `randn_like(clean_latents)` noise and σ are
   bf16-quantized (`train_sana.py:542`; `scale_noise` casts sigmas to sample dtype).
   `target = noise - z` computed in bf16 (`core/loss_sana.py:129`) before `.float()` in MSE
   (`:132`). EMA shadows bf16 (`train_sana.py:283-287`).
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

---

## Net 1:1-comparison priorities vs official `train_video_scripts`

- latent normalization (`latents_mean`/`latents_std`) — missing here (§5)
- flow shift 8.0 vs 1.0 (§3)
- bf16 master weights / bf16 noise+sigma quantization (§6 item 5)
- fp32 VAE expectation commented out (§5)
- frame-count / native-fps handling (16 fps native, 81 frames, 4× temporal snap — consistent
  between `largest_valid_frame_count` and Wan's `(F-1)/4+1`, but not configurable from args)

These priorities are the input to the comparison-harness work tracked in
`EveryDream2trainer-2up`.
