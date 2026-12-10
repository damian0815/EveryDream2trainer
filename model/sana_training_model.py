"""
Backwards-compatibility shim (bd EveryDream2trainer-s6t.2).

The SANA-specific container/loader/savers now live in the generic,
spec-driven model/diffusers_training_model.py. Everything here re-exports or
delegates so existing imports keep working unchanged:

  * train_sana.py        → SanaTrainingModel, _is_dispatched, load_sana_model, save_sana_model
  * utils/sample_generator.py → SanaTrainingModel, load_sana_model
  * core/step.py         → SanaTrainingModel (type hint)
  * tests                → _ensure_video_vae_fp32, _is_dispatched

``SanaTrainingModel`` is an ALIAS, not a subclass: utils/sample_generator.py
dispatches with ``type(model) != SanaTrainingModel``, so the generic loader's
return value must be exactly this type.

train_sana.py remains SANA-only by definition, so load_sana_model may fall
back to sana/sana-video from args.is_video when detection finds nothing; the
generic train_diffusers.py entry point (s6t.5) uses detect_base() directly,
where no-silent-fallback applies.
"""
from __future__ import annotations

from argparse import Namespace
from typing import Literal

from model.bases import spec_for
from model.bases import detect_base
from model.diffusers_training_model import (
    BypassSanaBlockTensor,
    DiffusersTrainingModel,
    _ensure_video_vae_fp32,
    _is_dispatched,
    _try_load_self_flow_state,
    load_diffusers_model,
    save_diffusers_lora,
    save_diffusers_model,
    _inject_self_flow_sana as _inject_self_flow,
)

__all__ = [
    "SanaTrainingModel",
    "load_sana_model",
    "save_sana_model",
    "save_sana_lora",
    "_is_dispatched",
    "_ensure_video_vae_fp32",
    "_inject_self_flow",
    "BypassSanaBlockTensor",
    "_load_sana_pipeline",
]

SanaTrainingModel = DiffusersTrainingModel


def load_sana_model(args: Namespace) -> SanaTrainingModel:
    """Legacy SANA entry point: resolves the sana / sana-video spec and
    delegates to the generic spec-driven loader."""
    is_video = getattr(args, "is_video", False)
    try:
        spec = detect_base(args.model_id, is_video=is_video)
    except ValueError:
        # train_sana.py only ever trains SANA bases; a model name the detector
        # cannot classify keeps working with the base the CLI already implied.
        spec = spec_for("sana-video" if is_video else "sana")
    return load_diffusers_model(args, spec)


def save_sana_model(to_folder: str, model: SanaTrainingModel, optimizer,
                    global_step: int, num_samples: int, lora: bool = False) -> None:
    """Transformer-only checkpoint + model_id.txt (delegates to the generic
    save_diffusers_model; identical on-disk layout for SANA)."""
    save_diffusers_model(to_folder, model, optimizer, global_step, num_samples, lora=lora)


def save_sana_lora(model: SanaTrainingModel, save_path: str) -> None:
    """LoRA adapter + model_id.txt (delegates to the generic save_diffusers_lora)."""
    save_diffusers_lora(model=model, save_path=save_path)


def _load_sana_pipeline(repo_id, dtype, te_quantization: Literal['none', 'int8', 'int4'] = 'none',
                        is_video: bool = False):
    """Deprecated internal helper kept for any script that imported it; loads
    through the generic pipeline loader for the sana / sana-video spec."""
    from argparse import Namespace as _NS  # noqa: PLC0415
    spec = spec_for("sana-video" if is_video else "sana")
    args = _NS(model_id=repo_id, te_quantization=te_quantization,
               backbone_quantization="none", lora=False, lora_resume=None,
               trust_remote_code=False)
    pipe = _load_diffusers_pipeline_for_shim(args, spec)
    if spec.reinit_scheduler:
        pipe.scheduler = type(pipe.scheduler).from_config(pipe.scheduler.config)
    return pipe


def _load_diffusers_pipeline_for_shim(args, spec):
    from model.diffusers_training_model import _load_diffusers_pipeline
    return _load_diffusers_pipeline(args, spec)
