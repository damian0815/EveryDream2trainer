"""
Shared offload/reload helpers for pause/resume training.

Both train.py (SD/SDXL via TrainingModel) and the generic modern-diffusers
training entry points use these to move model components off the GPU during a
training pause and back on when resuming.

Dispatch is spec-driven (bd EveryDream2trainer-s6t.4): a model carrying a
``TrainBaseSpec`` (``model.spec``) follows the modern branch, which resolves
the backbone through ``spec.backbone_attr`` and NEVER forces a dtype on reload
— modern bases keep their per-module dtypes from ``spec.dtype_policy``. Models
without a spec (legacy train.py TrainingModel) follow the untouched legacy
branch. The two branches are a hard top-level ``if/else`` — the modern branch
must never fall through into the legacy ``hasattr`` paths, because
DiffusersTrainingModel aliases ``unet``/``transformer`` to the same backbone:
falling through would double-move it and overwrite mixed dtypes with
train_dtype.
"""
import gc
import logging

import torch
import torch.nn as nn


def _unwrap(m: nn.Module) -> nn.Module:
    """Strip DDP wrapper if present."""
    return m.module if isinstance(m, torch.nn.parallel.DistributedDataParallel) else m


def _is_dispatched(module: nn.Module) -> bool:
    """Check if *module* is under accelerate dispatch (device_map or BitsAndBytes).

    When a module is dispatched, calling .to() raises:
        "You shouldn't move a model that is dispatched using accelerate hooks"
    """
    return hasattr(module, '_hf_hook') or getattr(module, 'hf_quantizer', None) is not None


# ---------------------------------------------------------------------------
# Modern (spec-driven) branch — DiffusersTrainingModel and successors
# ---------------------------------------------------------------------------

def _unload_model_for_pause_spec(model, spec) -> None:
    backbone = getattr(model, spec.backbone_attr, None)
    if backbone is not None and not _is_dispatched(_unwrap(backbone)):
        _unwrap(backbone).to('cpu')

    # Text encoders: load_textenc_to_device is the model's own dispatched-safe
    # mover; text_encoder_2 (multi-encoder bases) needs the same guard.
    if hasattr(model, 'load_textenc_to_device'):
        model.load_textenc_to_device('cpu')
    te2 = getattr(model, 'text_encoder_2', None)
    if te2 is not None and not _is_dispatched(te2):
        te2.to('cpu')

    if hasattr(model, 'load_vae_to_device'):
        model.load_vae_to_device('cpu')

    # In-memory backbone EMA (a plain deepcopy — never dispatched, guarded
    # anyway against future QLoRA-style EMA placement).
    ema = getattr(model, 'backbone_ema', None)
    if ema is not None and not _is_dispatched(ema):
        ema.to('cpu')

    sf_head = getattr(model, 'self_flow_proj_head', None)
    if sf_head is not None and not _is_dispatched(sf_head):
        sf_head.to('cpu')


def _reload_model_for_resume_spec(model, spec, device: torch.device, args=None) -> None:
    # No dtype arguments here on purpose: modern components already carry the
    # dtype the spec loaded them with (spec.dtype_policy, possibly mixed —
    # e.g. an fp32 Wan VAE beside a bf16 backbone). Forcing train_dtype on
    # reload would silently destroy that parity (bd g12.7 class of bug).
    backbone = getattr(model, spec.backbone_attr, None)
    if backbone is not None and not _is_dispatched(_unwrap(backbone)):
        _unwrap(backbone).to(device)

    # VAE before text encoders, matching the legacy reload order.
    if hasattr(model, 'load_vae_to_device'):
        model.load_vae_to_device(device)
    if hasattr(model, 'load_textenc_to_device'):
        model.load_textenc_to_device(device)
    te2 = getattr(model, 'text_encoder_2', None)
    if te2 is not None and not _is_dispatched(te2):
        te2.to(device)

    ema = getattr(model, 'backbone_ema', None)
    if ema is not None and not _is_dispatched(ema):
        ema.to(device)

    sf_head = getattr(model, 'self_flow_proj_head', None)
    if sf_head is not None and not _is_dispatched(sf_head):
        sf_head.to(device)

    # ── Re-apply gradient checkpointing if it was enabled ─────────────────
    if args is not None and getattr(args, 'gradient_checkpointing', False):
        # The k-bit loader path owns GC for QLoRA backbones
        # (peft.prepare_model_for_kbit_training) — re-enabling here would
        # double-enable (bd s6t.2 ownership rule).
        if backbone is not None and not getattr(model, 'is_kbit_prepared', False):
            backbone.enable_gradient_checkpointing()
        if spec.capabilities.te_trainable:
            te = getattr(model, 'text_encoder', None)
            if te is not None and hasattr(_unwrap(te), 'gradient_checkpointing_enable'):
                _unwrap(te).gradient_checkpointing_enable()
            if te2 is not None and hasattr(_unwrap(te2), 'gradient_checkpointing_enable'):
                _unwrap(te2).gradient_checkpointing_enable()


# ---------------------------------------------------------------------------
# Entry points
# ---------------------------------------------------------------------------

def unload_model_for_pause(model) -> None:
    """
    Move every GPU-resident model component to CPU.

    Spec-carrying models take the modern branch; legacy TrainingModel
    (no spec) keeps the historical hasattr-based behavior untouched.
    Safe to call when a component is already on CPU or is None.
    .to() calls are guarded against accelerate-dispatched modules.
    """
    spec = getattr(model, 'spec', None)
    if spec is not None:
        _unload_model_for_pause_spec(model, spec)
    else:
        # ── Primary NN (legacy TrainingModel is unet-only) ────────────────
        if hasattr(model, 'unet') and model.unet is not None and not _is_dispatched(_unwrap(model.unet)):
            _unwrap(model.unet).to('cpu')

        # ── Text encoders ─────────────────────────────────────────────────
        if hasattr(model, 'load_textenc_to_device'):
            model.load_textenc_to_device('cpu')
        # text_encoder_2 is handled by load_textenc_to_device on TrainingModel

        # ── VAE ───────────────────────────────────────────────────────────
        if hasattr(model, 'load_vae_to_device'):
            model.load_vae_to_device('cpu')

        # ── EMA (in-memory) — TrainingModel only ──────────────────────────
        for ema_attr in ('unet_ema', 'text_encoder_ema', 'text_encoder_2_ema'):
            ema = getattr(model, ema_attr, None)
            if ema is not None:
                ema.to('cpu')

        # ── Self-flow projection head only (teacher IS the main EMA) ─────
        sf_head = getattr(model, 'self_flow_proj_head', None)
        if sf_head is not None:
            sf_head.to('cpu')

        # ── CLIP model — TrainingModel only ───────────────────────────────
        clip = getattr(model, 'clip_model', None)
        if clip is not None:
            clip.to('cpu')
        clip_proc = getattr(model, 'clip_processor', None)
        if clip_proc is not None and hasattr(clip_proc, 'to'):
            clip_proc.to('cpu')

    gc.collect()
    torch.cuda.empty_cache()
    logging.info("Model components offloaded to CPU")


def reload_model_for_resume(model, device: torch.device,
                            train_dtype: torch.dtype | None = None,
                            vae_dtype: torch.dtype | None = None,
                            args=None) -> None:
    """
    Move all model components back to *device*.

    Spec-carrying models take the modern branch, which ignores
    *train_dtype*/*vae_dtype entirely (components keep their loaded
    per-module dtypes). For legacy TrainingModel (no spec),
    *train_dtype* / *vae_dtype* are the SD/SDXL move dtypes, exactly as
    before. *args* drives gradient-checkpointing re-apply on both branches.
    """
    spec = getattr(model, 'spec', None)
    if spec is not None:
        _reload_model_for_resume_spec(model, spec, device, args=args)
    else:
        # ── Primary NN (legacy TrainingModel is unet-only) ────────────────
        if hasattr(model, 'unet') and model.unet is not None and not _is_dispatched(_unwrap(model.unet)):
            _unwrap(model.unet).to(device, dtype=train_dtype)

        # ── VAE (load before text encoders, matching train.py order) ──────
        if hasattr(model, 'vae') and model.vae is not None and not _is_dispatched(model.vae):
            model.vae.to(device, dtype=vae_dtype)

        # ── Text encoders ─────────────────────────────────────────────────
        if hasattr(model, 'text_encoder') and model.text_encoder is not None:
            if not _is_dispatched(model.text_encoder):
                # SD/SDXL: follow the same dtype logic as train.py setup
                if args is not None and getattr(args, 'disable_textenc_training', False) and getattr(args, 'amp', False):
                    _unwrap(model.text_encoder).to(device, dtype=torch.float16)
                else:
                    _unwrap(model.text_encoder).to(device, dtype=train_dtype)
            if hasattr(model, 'text_encoder_2') and model.text_encoder_2 is not None and not _is_dispatched(_unwrap(model.text_encoder_2)):
                if args is not None and getattr(args, 'disable_textenc_training', False) and getattr(args, 'amp', False):
                    _unwrap(model.text_encoder_2).to(device, dtype=torch.float16)
                else:
                    _unwrap(model.text_encoder_2).to(device, dtype=train_dtype)

        # ── EMA (in-memory) — TrainingModel only ──────────────────────────
        for ema_attr in ('unet_ema', 'text_encoder_ema', 'text_encoder_2_ema'):
            ema = getattr(model, ema_attr, None)
            if ema is not None:
                ema.to(device)

        # ── Self-flow projection head only (teacher IS the main EMA) ─────
        sf_head = getattr(model, 'self_flow_proj_head', None)
        if sf_head is not None:
            sf_head.to(device)

        # ── CLIP model — TrainingModel only ───────────────────────────────
        clip = getattr(model, 'clip_model', None)
        if clip is not None:
            clip.to(device)
        clip_proc = getattr(model, 'clip_processor', None)
        if clip_proc is not None and hasattr(clip_proc, 'to'):
            clip_proc.to(device)

        # ── Re-apply gradient checkpointing if it was enabled ─────────────
        if args is not None and getattr(args, 'gradient_checkpointing', False):
            if hasattr(model, 'unet') and model.unet is not None:
                _unwrap(model.unet).enable_gradient_checkpointing()
                if hasattr(_unwrap(model.text_encoder), 'gradient_checkpointing_enable'):
                    _unwrap(model.text_encoder).gradient_checkpointing_enable()
                if hasattr(model, 'text_encoder_2') and model.text_encoder_2 is not None:
                    if hasattr(_unwrap(model.text_encoder_2), 'gradient_checkpointing_enable'):
                        _unwrap(model.text_encoder_2).gradient_checkpointing_enable()

    gc.collect()
    torch.cuda.empty_cache()
    logging.info("Model components reloaded to %s", device)
