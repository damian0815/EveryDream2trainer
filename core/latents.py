"""Spec-driven VAE latent encoding + normalization dispatch (bd EveryDream2trainer-s6t.3).

The two places model families genuinely differ in the VAE leg of training are
(a) which posterior statistic to take and (b) how raw latents become training
latents. Both are tables here, keyed by ``TrainBaseSpec`` fields:

- posterior: ``AutoencoderDC`` exposes ``.latent``; ``AutoencoderKL``/
  ``AutoencoderKLWan`` expose ``.latent_dist`` — ``mode`` vs ``sample`` comes
  from ``spec.default_latent_sample`` (s78: sana-video trains on the
  deterministic posterior mean, sana image on the shipped sample).
- normalization via ``_LATENT_NORMALIZER_FNS`` keyed by
  ``spec.latent_norm_kind`` (overridable per call for the comparison harness).

Each normalizer owns the final cast to the backbone dtype because the
original orderings differ and are bit-relevant: SANA image casts *then*
scales, SANA video normalizes at VAE precision (fp32 under
``--sana_video_vae_dtype fp32``) *then* casts — reordering would change the
s78 video-parity values (bd g12).

The ``stage_dump`` hooks (VAE_ENCODE_RAW / LATENTS_SCALED) are preserved so
the SANA video comparison harness (doc/SANA_VIDEO_DEBUG.md) keeps working.
"""
from __future__ import annotations

from typing import Callable, Optional

import torch

from utils import stage_dump
from utils.stage_dump import Stage


# ---------------------------------------------------------------------------
# Normalizers: (latents, vae, dtype) -> training latents
# ---------------------------------------------------------------------------

def _norm_scaling_factor(latents: torch.Tensor, vae, dtype: torch.dtype) -> torch.Tensor:
    """``latents * vae.config.scaling_factor`` — SANA image (DC-AE) and the SD
    convention (train_sana.py's image branch, cast-then-scale order kept)."""
    return latents.to(dtype) * vae.config.scaling_factor


def _norm_shift_scale(latents: torch.Tensor, vae, dtype: torch.dtype) -> torch.Tensor:
    """``(latents - shift_factor) * scaling_factor`` — FLUX / SD3 / Z-Image /
    OpenMOSS style VAEs. shift_factor is optional on VAE configs (defaults 0)."""
    latents = latents.to(dtype)
    shift = getattr(vae.config, "shift_factor", 0.0)
    return (latents - shift) * vae.config.scaling_factor


def _norm_wan_channel_norm(latents: torch.Tensor, vae, dtype: torch.dtype) -> torch.Tensor:
    """Per-channel normalization ``(z - latents_mean) / latents_std`` for VAEs
    that ship a channel-wise mean/std instead of a scalar ``scaling_factor``
    (AutoencoderKLWan, AutoencoderKLQwenImage).

    Math ported verbatim from ``train_sana.py::_wan_normalize_latents`` (s78):
    computed at the latents' own precision — the official normalizes inside
    the fp32 wrapper, so with ``--sana_video_vae_dtype fp32`` this runs in
    fp32 before the cast to the backbone dtype.

    The norm axes come from ``latents.ndim``, not a hardcoded 5D view: Krea 2
    encodes 4D image latents, where a ``(1, z, 1, 1, 1)`` view would broadcast
    against ``(B, z, H, W)`` into a 5D ``(1, B, z, H, W)`` result instead of
    normalizing per channel (bd s6t.6).
    """
    z_dim = vae.config.z_dim
    shape = (1, z_dim) + (1,) * (latents.ndim - 2)
    mean = torch.tensor(list(vae.config.latents_mean), dtype=torch.float32).view(shape)
    std = torch.tensor(list(vae.config.latents_std), dtype=torch.float32).view(shape)
    mean = mean.to(latents.device, latents.dtype)
    std = std.to(latents.device, latents.dtype)
    return ((latents - mean) / std).to(dtype)


def _norm_none(latents: torch.Tensor, vae, dtype: torch.dtype) -> torch.Tensor:
    """No-op scale 1.0 — the pre-fix broken-as-shipped SANA video distribution,
    kept selectable for the bd g12.1/g12.4 comparison-harness repro."""
    return latents.to(dtype)


#: ``spec.latent_norm_kind`` (or ``latent_norm_override``) → normalizer.
#: Values are plain functions — hence the ``_FNS`` suffix (bd s6t.3).
#: ``wan_channel_norm`` / ``qwen_channel_norm`` are deliberately the SAME
#: function under two names: sana-video's s78 parity docs and the
#: ``--latent_norm`` CLI speak the Wan name, while Krea 2's VAE is
#: ``AutoencoderKLQwenImage`` — the spec row should read like the model it
#: describes, and the math (per-channel mean/std) is identical.
_LATENT_NORMALIZER_FNS: dict[str, Callable[..., torch.Tensor]] = {
    "scaling_factor": _norm_scaling_factor,
    "shift_scale": _norm_shift_scale,
    "wan_channel_norm": _norm_wan_channel_norm,
    "qwen_channel_norm": _norm_wan_channel_norm,
    "none": _norm_none,
}


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------

def encode_latents(model, images: torch.Tensor, device: torch.device,
                   *,
                   slice_size: int = None,
                   latent_norm_override: Optional[str] = None,
                   latent_sample_override: Optional[str] = None) -> torch.Tensor:
    """Encode a pixel batch into training latents via ``model.vae``.

    Args:
        model: spec-driven container (needs ``model.spec`` for the dispatch
            keys and ``model.dtype`` for the final cast).
        images: (B, C, H, W) or (B, C, F, H, W) pixels in the VAE's expected
            range, moved to *device* and cast to the VAE's own dtype here.
        slice_size: max batch per internal VAE pass (VRAM saver), mirroring
            train_sana.py's ``repeat_with_oom_handling`` usage.
        latent_norm_override: force a normalizer key ('none' reproduces the
            pre-fix harness run; maps from the legacy --sana_video_latent_norm
            values by the train_sana.py shim).
        latent_sample_override: 'sample' | 'mode' posterior draw, overriding
            ``spec.default_latent_sample`` (legacy --sana_latent_sample).

    Returns:
        latents cast to ``model.dtype`` after normalization.
    """
    spec = getattr(model, "spec", None)
    if spec is None:
        raise TypeError(
            f"{type(model).__name__} carries no TrainBaseSpec — the generic "
            "latent dispatch only serves spec-driven models (legacy train.py "
            "keeps its own encode path)."
        )

    if slice_size is not None:
        results = [
            encode_latents(model, images[start:start + slice_size], device,
                           latent_norm_override=latent_norm_override,
                           latent_sample_override=latent_sample_override)
            for start in range(0, images.shape[0], slice_size)
        ]
        return torch.cat(results, dim=0)

    kind = (latent_norm_override if latent_norm_override is not None
            else spec.latent_norm_kind)
    sample_mode = (latent_sample_override if latent_sample_override is not None
                   else spec.default_latent_sample)
    try:
        normalize = _LATENT_NORMALIZER_FNS[kind]
    except KeyError:
        raise KeyError(
            f"Unknown latent_norm_kind {kind!r} (known: "
            f"{', '.join(_LATENT_NORMALIZER_FNS)})"
        ) from None

    # Cast pixels to the VAE's dtype, not the transformer's (train_sana.py).
    vae_dtype = next(model.vae.parameters()).dtype
    with torch.no_grad():
        encoded = model.vae.encode(images.to(device, dtype=vae_dtype))
        if hasattr(encoded, "latent"):          # AutoencoderDC
            latents = encoded.latent
        elif sample_mode == "mode":             # deterministic posterior mean
            latents = encoded.latent_dist.mode()
        else:                                   # shipped posterior sample
            latents = encoded.latent_dist.sample()

    is_video = bool(getattr(model, "is_video", spec.is_video))
    stage_dump.dump_stage(latents, Stage.VAE_ENCODE_RAW, extra={"is_video": is_video})
    out = normalize(latents, model.vae, model.dtype)
    extra = {"video_latent_norm": kind, "latent_sample": sample_mode} if is_video else None
    stage_dump.dump_stage(out, Stage.LATENTS_SCALED, extra=extra)
    return out
