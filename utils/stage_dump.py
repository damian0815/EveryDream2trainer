"""Per-stage tensor dumps for the SANA video 1:1 comparison harness (bead 2up.3).

Stages are string ids defined by the Stage enum; STAGE_ORDER is the single
source of truth for pipeline position, mirroring doc/SANA_VIDEO_DEBUG.md
section 1 — keep the list and the doc in sync:

  Stage.FRAMES_PYAV       decoded raw frames after PyAV (numpy, (F,H,W,C))
  Stage.FRAMES_NORMALIZED frames in [-1,1], permuted to (C,F,H,W)
  Stage.VAE_ENCODE_RAW    VAE encode output BEFORE any normalization/scaling
  Stage.LATENTS_SCALED    latents after normalization/scaling — feeds noising
  Stage.NOISE             sampled noise (post Hungarian match, if enabled)
  Stage.TIMESTEPS_SIGMA   timestep values (sub='t') + sigmas (sub='sigma')
  Stage.NOISY_LATENTS     z_t fed to the transformer as hidden_states
  Stage.PROMPT_EMBEDS     text embeddings; attention mask as sub='mask'
  Stage.MODEL_PRED        transformer prediction
  Stage.LOSS_TARGET       flow target (noise - z); per-element loss sub='loss'

Behavior contract:
- Everything no-ops until set_dump_dir() is called (--debug_dump_dir unset).
- Dumps never read or advance any RNG and never mutate tensors (CPU clones
  only), so training behavior is bit-identical with the harness on or off.
- Dumps are capped per (stage, sub) key (default 8): stage-1/2 frame tensors
  are ~100 MB each and dataloader workers would otherwise dump every clip of
  every epoch. A capped stage simply stops writing.
- File layout: NN_<stage>[_sub]_KKKK.pt + matching .json sidecar (NN is the
  STAGE_ORDER position, for sortable names only — identity lives in the stage
  string). Sidecars carry stage, sub, counter, step, dtype/shape/device and
  mean/std/min/max stats. Stages 1-2 are written from forked dataloader
  workers (they inherit the module state set before the loader was built);
  their 'step' is informational.

Stage ids NOISY_LATENTS/MODEL_PRED/LOSS_TARGET are emitted from
core.loss_diffusers.compute_diffusers_loss (core.loss_sana delegates to it), so
any extra forwards through that function (teacher distillation, DPO, self-flow)
consume dump budget too — harness runs keep those paths off.
"""
import json
import logging
import threading
from enum import Enum
from pathlib import Path

import torch


class Stage(str, Enum):
    """String ids double as str, so they serialize/compare transparently."""
    FRAMES_PYAV = "frames_pyav"
    FRAMES_NORMALIZED = "frames_normalized"
    VAE_ENCODE_RAW = "vae_encode_raw"
    LATENTS_SCALED = "latents_scaled"
    NOISE = "noise"
    TIMESTEPS_SIGMA = "timesteps_sigma"
    NOISY_LATENTS = "noisy_latents"
    PROMPT_EMBEDS = "prompt_embeds"
    MODEL_PRED = "model_pred"
    LOSS_TARGET = "loss_target"


# Pipeline order; index+1 is the numeric file prefix. Keep in sync with
# doc/SANA_VIDEO_DEBUG.md section 1.
STAGE_ORDER = [
    Stage.FRAMES_PYAV,
    Stage.FRAMES_NORMALIZED,
    Stage.VAE_ENCODE_RAW,
    Stage.LATENTS_SCALED,
    Stage.NOISE,
    Stage.TIMESTEPS_SIGMA,
    Stage.NOISY_LATENTS,
    Stage.PROMPT_EMBEDS,
    Stage.MODEL_PRED,
    Stage.LOSS_TARGET,
]

DEFAULT_PER_STAGE_CAP = 8

_dump_state = {"dir": None, "cap": DEFAULT_PER_STAGE_CAP}
_counters: dict = {}
_current_step = 0
_lock = threading.Lock()


def set_dump_dir(path, per_stage_cap: int = DEFAULT_PER_STAGE_CAP) -> None:
    """Enable dumping into `path` (created if missing). None/'' disables.
    per_stage_cap bounds stored tensors per (stage, sub) key by count."""
    _dump_state["dir"] = Path(path) if path else None
    _dump_state["cap"] = max(1, int(per_stage_cap))
    _counters.clear()
    if _dump_state["dir"]:
        _dump_state["dir"].mkdir(parents=True, exist_ok=True)
        logging.info(
            f" * [stage dump] enabled -> {_dump_state['dir']} "
            f"(cap {_dump_state['cap']}/stage)")


def get_dump_dir():
    return _dump_state["dir"]


def set_current_step(step: int) -> None:
    global _current_step
    _current_step = int(step)


def _resolve_stage(stage) -> Stage:
    try:
        return Stage(stage)
    except ValueError:
        valid = ", ".join(s.value for s in STAGE_ORDER)
        raise ValueError(f"unknown stage {stage!r}; expected one of: {valid}") from None


def dump_stage(tensor, stage, sub: str = "", extra: dict | None = None) -> None:
    """Persist tensor (torch or numpy) under `stage` (Stage or its value).
    No-op when disabled. Read-only w.r.t. the tensor; no RNG consumed."""
    if _dump_state["dir"] is None:
        return
    stage = _resolve_stage(stage)

    with _lock:
        key = (stage.value, sub)
        count = _counters.get(key, 0)
        if count >= _dump_state["cap"]:
            return
        _counters[key] = count + 1

    name = (f"{STAGE_ORDER.index(stage) + 1:02d}_{stage.value}"
            + (f"_{sub}" if sub else "") + f"_{count:04d}")
    t = tensor.detach().cpu().clone() if isinstance(tensor, torch.Tensor) else torch.from_numpy(tensor)
    stats = t.float()
    sidecar = {
        "stage": stage.value,
        "stage_index": STAGE_ORDER.index(stage) + 1,
        "sub": sub or None,
        "counter": count,
        "step": _current_step,
        "dtype": str(tensor.dtype),
        "shape": list(tensor.shape),
        "device": str(getattr(tensor, "device", "cpu")),
        "mean": stats.mean().item(),
        "std": stats.std().item() if stats.numel() > 1 else 0.0,
        "min": stats.min().item(),
        "max": stats.max().item(),
        "extra": extra or {},
    }
    torch.save(t, _dump_state["dir"] / f"{name}.pt")
    with open(_dump_state["dir"] / f"{name}.json", "w", encoding="utf-8") as f:
        json.dump(sidecar, f, indent=2)
