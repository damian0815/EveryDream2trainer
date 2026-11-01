# Diffusion-DPO (RLHF) for SANA

Direct Preference Optimization for diffusion models, implemented as an RLHF loss
for SANA training.  The method trains the model to prefer "good" images over
"bad" images using paired preference data.  The EMA transformer serves as the
frozen reference model (online DPO variant).

DPO is one form of RLHF.  See `doc/RLHF.md` for how it relates to other
RLHF variants.

## Data convention

```
photo.jpg          <- good image (chosen)
photo.dpobad.jpg   <- bad image (rejected)
photo.txt          <- caption (shared)
```

Supported sidecar extensions: `.png`, `.jpg`, `.jpeg`, `.bmp`, `.jfif`, `.webp`.

During dataset scan, `.dpobad.<ext>` files are excluded from the dataset
(`utils/fs_helpers.py::is_image`), so they are never treated as standalone
training images.  During hydration, if a `.dpobad.<ext>` file exists alongside
the good image, it is loaded with the **same spatial transforms** (jitter crop,
trim, resize, horizontal flip) and returned as `example["dpo_bad"]`.  Spatial
alignment is critical: the two images must occupy the same pixel space so their
velocity predictions are comparable.

## Loss algorithm

Inputs: one caption, one good image, one bad image.

1. Add noise.  Same noise at the same noise level to both images.
2. Policy forward.  Noisy good + bad + caption through the trainable model.
3. Reference forward.  Same inputs through the frozen EMA model.
4. Compute errors.  Per-sample MSE against the true velocity (`noise - z`) for
   all four: policy-good, policy-bad, ref-good, ref-bad.
5. Preference signal.
   ```
   signal = -beta * ((policy_good - ref_good) - (policy_bad - ref_bad))
   ```
6. DPO loss.  `loss = -log(sigmoid(signal))`
7. Update.  Backprop through the policy only.  The reference (EMA) is not
   updated by the DPO loss; it continues to be updated by the normal EMA
   mechanism.

## Enabling it

DPO is implemented on the **SANA path only** (`train_sana.py`).  The SD/SDXL
path (`train.py`) does not support it.

Config flags (JSON config or CLI):

| Arg | Type | Default | Purpose |
|---|---|---|---|
| `--dpo_p` | float | `0.0` | Probability of DPO loss per step (`0.0` = disabled) |
| `--dpo_beta` | float | `0.1` | DPO temperature/scale factor |
| `--dpo_signal_clip` | float | `10.0` | Clamp DPO preference signal to `[-clip, clip]` to prevent collapse |
| `--dpo_reference` | str | unset | Frozen reference for DPO: path to a transformer safetensors file, or `frozen` (snapshot at training start). If unset, the EMA is used. |
| `--load_dpo_bad` | bool | `false` | Load `.dpobad` images during hydration (required for DPO) |
| `--ema_device` | str | auto | Force-enabled to `"cuda"` when DPO is on |

Example config snippet:

```json
{
  "model_id": "Efficient-Large-Model/SANA1.5_1.6B_1024px_diffusers",
  "dpo_p": 0.5,
  "dpo_beta": 0.1,
  "load_dpo_bad": true,
  "ema_device": "cuda"
}
```

When `dpo_p > 0`, EMA is auto-force-enabled as the reference model (if it was
not already).  If VRAM is tight, use `"ema_device": "disk"`.

## Runtime behaviour

- `EveryDreamBatch` loads the `.dpobad` sidecar with identical spatial transforms.
- `collate_fn` stacks them into `batch["dpo_bad"]` (or `None` if no paired data
  in that batch).
- In `nibble_loss_fn`, if `dpo_bad` is present and `random() < dpo_p`, samples
  that have a non-zero bad image switch from the base loss to the DPO loss.  The
  policy-good forward pass is reused from the base pass to avoid a duplicate
  forward.
- Batches with no paired data fall back to the normal base loss.
- **Mixed batches are fine.**  Within a batch, `dpo_mask` selects the samples that
  actually have a non-zero (real) bad image.  Paired samples get the DPO loss;
  unpaired samples keep the base loss.  Zero-filled placeholders (used when only
  some images in a batch have a `.dpobad` sidecar) are detected via
  `dpo_bad_images.sum(...) != 0` and excluded from DPO.
- DPO is image-only: in video mode `dpo_bad` is set to `None`.

## Requirements

- SANA model (`train_sana.py`).
- EMA enabled (auto, but ensure VRAM budget).
- At least some images with a `.dpobad` sidecar; otherwise DPO never triggers.

## Related code

- `core/loss_sana.py` — `compute_sana_loss`, `compute_sana_dpo_loss`
- `data/image_train_item.py` — `pathname_dpobad`, `load_dpobad`, trim refactor
- `data/every_dream.py` — `collate_fn` (stacks `dpo_bad`)
- `train_sana.py` — `nibble_loss_fn` DPO branch, force-enable EMA
- `utils/fs_helpers.py` — `is_image` filters `.dpobad` files
- `utils/train_args.py` — `--dpo_p`, `--load_dpo_bad`

## Tests

- `test/test_loss_sana_dpo.py` — unit tests for `compute_sana_dpo_loss`.
- `test/test_image_train_item.py` — spatial-alignment tests for `dpo_bad` hydration.
