# RLHF in EveryDream2trainer

RLHF (Reinforcement Learning from Human Feedback) is the umbrella term for
training a model from human preference or reward signal rather than from a fixed
dataset alone.  EveryDream2trainer currently implements one RLHF variant:

## Implemented: Diffusion-DPO

Direct Preference Optimization for diffusion models.  Uses paired
chosen/rejected images plus a frozen reference (EMA) model, and optimises a
preference loss directly — no separate reward model is trained.

- SANA path only (`train_sana.py`).
- See `doc/DPO.md` for full usage, data convention, and config flags.

## Not implemented (future work)

- **Reward-model RLHF** (PPO / DDPO / ReFL): requires a trained reward model,
  sample generation, scoring, and policy-gradient updates.  This is a separate
  subsystem and does not fit the standard nibble accumulation loop.
- **SD/SDXL DPO**: the existing DPO implementation is SANA-only.  Porting it to
  `train.py` would mirror the SANA path: thread `dpo_bad` through
  `EveryDreamBatch` (already present in `collate_fn`) and add a branch in
  `train_step`'s `nibble_loss_fn`.
- **Online / iterative preference data**: model generates samples, a rater labels
  them, and training repeats.  This is a data-pipeline concern rather than a
  training-loop flag.

## How preference data flows (DPO)

1. Place a `.dpobad.<ext>` sidecar next to each chosen image.
2. Enable `--load_dpo_bad` and set `--dpo_p > 0`.
3. EMA is auto-enabled as the reference model.
4. At runtime, batches self-describe via the presence of `dpo_bad`; samples with
   paired data use the DPO loss, others use the base loss.
