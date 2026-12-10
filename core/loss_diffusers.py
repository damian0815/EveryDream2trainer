"""Spec-driven flow-matching / diffusion loss with table-driven backbone
forward dispatch (bd EveryDream2trainer-s6t.3).

Extracted from ``core/loss_sana.py`` (which keeps its public API as a thin
delegate). The two model-family differences that used to be hardcoded — the
transformer forward kwargs and the prediction target — are now tables keyed by
``TrainBaseSpec.forward_adapter`` and ``TrainBaseSpec.prediction_target``.
Conditioning arrives as a :class:`core.conditioning.ConditioningBatch`, so
mask-less and pooled-conditioning bases plug in without touching this code.

Timestep sampling stays upstream (``core/loss.py`` +
``TrainFlowMatchEulerDiscreteScheduler.get_shifted_timesteps()``), matching the
SD2/SDXL flow-matching training path — see the theory note in loss_sana.py.

Flow matching forward process:

    z_t = (1 - σ) · z₀  +  σ · ε       ε ~ N(0, I),  σ ∈ [0, 1]

Trained to predict the velocity  v = ε − z₀:

    loss = MSE(backbone(z_t, t), v)

Stage-dump hooks (NOISY_LATENTS / MODEL_PRED / LOSS_TARGET) and bf16 autocast
on CUDA are preserved from core/loss_sana.py so the SANA video comparison
harness (doc/SANA_VIDEO_DEBUG.md) and the g12 probes keep working unchanged.
"""
from __future__ import annotations

import logging
from contextlib import nullcontext
from typing import Callable, Tuple

import torch
import torch.nn.functional as F

from core.conditioning import ConditioningBatch
from model.bases import TrainBaseSpec
from utils import stage_dump
from utils.stage_dump import Stage


def _log_tensor_stats(name: str, t: torch.Tensor) -> None:
    """Logs a one-line summary of a tensor's value range; warns on NaN/inf."""
    has_nan = t.isnan().any().item()
    has_inf = t.isinf().any().item()
    if has_nan or has_inf:
        logging.warning(
            f"compute_diffusers_loss: {name} contains "
            f"{'NaN ' if has_nan else ''}{'inf' if has_inf else ''}  "
            f"shape={tuple(t.shape)} dtype={t.dtype}"
        )
    else:
        logging.debug(
            f"compute_diffusers_loss: {name}  "
            f"min={t.float().min().item():.4f}  "
            f"max={t.float().max().item():.4f}  "
            f"shape={tuple(t.shape)} dtype={t.dtype}"
        )


# ---------------------------------------------------------------------------
# Forward adapters: (backbone, noisy_z, cond, timesteps) -> prediction
# ---------------------------------------------------------------------------

def _forward_sana(backbone: torch.nn.Module, noisy_z: torch.Tensor,
                  cond: ConditioningBatch, timesteps: torch.Tensor) -> torch.Tensor:
    """SANA image/video transformer call (kwargs + ``.sample`` output),
    verbatim from ``core/loss_sana.compute_sana_loss``."""
    return backbone(
        hidden_states=noisy_z,
        encoder_hidden_states=cond.embeds,
        timestep=timesteps,
        encoder_attention_mask=cond.mask,
    ).sample


def _forward_generic_transformer(backbone: torch.nn.Module, noisy_z: torch.Tensor,
                                 cond: ConditioningBatch, timesteps: torch.Tensor) -> torch.Tensor:
    """Standard diffusers DiT call (FLUX / SD3 / Z-Image style):
    hidden_states / encoder_hidden_states / timestep, with the optional
    encoder_attention_mask and pooled_projections streams fed from the
    ConditioningBatch when present. Output is unwrapped from ``.sample``,
    a ``.sample``-less model output, or a bare tuple/tensor."""
    kwargs: dict[str, torch.Tensor] = {
        "hidden_states": noisy_z,
        "encoder_hidden_states": cond.embeds,
        "timestep": timesteps,
    }
    if cond.mask is not None:
        kwargs["encoder_attention_mask"] = cond.mask
    if cond.pooled_embeds is not None:
        kwargs["pooled_projections"] = cond.pooled_embeds
    out = backbone(**kwargs)
    if hasattr(out, "sample"):
        return out.sample
    if isinstance(out, (tuple, list)):
        return out[0]
    return out


#: ``spec.forward_adapter`` → forward callable. Values are plain functions —
#: hence the ``_FNS`` suffix (bd s6t.3 naming convention).
_FORWARD_ADAPTER_FNS: dict[str, Callable[..., torch.Tensor]] = {
    "sana": _forward_sana,
    "generic_transformer": _forward_generic_transformer,
}


def _forward_fn_for(spec: TrainBaseSpec) -> Callable[..., torch.Tensor]:
    try:
        return _FORWARD_ADAPTER_FNS[spec.forward_adapter]
    except KeyError:
        raise KeyError(
            f"Unknown forward_adapter {spec.forward_adapter!r} for base "
            f"{spec.id!r} (known: {', '.join(_FORWARD_ADAPTER_FNS)})"
        ) from None


# ---------------------------------------------------------------------------
# Prediction targets
# ---------------------------------------------------------------------------

def _prediction_target(noise_scheduler, prediction_target: str,
                       z: torch.Tensor, noise: torch.Tensor,
                       timesteps: torch.Tensor) -> torch.Tensor:
    """Training target for ``spec.prediction_target``.

    - flow_velocity: v = ε − z₀ (rectified flow / SANA / FLUX family).
    - epsilon: ε (classic DDPM; the scheduler must still provide add_noise).
    - v_prediction: sqrt(ᾱ_t)·ε − sqrt(1−ᾱ_t)·z₀, requires a scheduler with
      ``alphas_cumprod`` (DDPM-style).
    """
    if prediction_target == "flow_velocity":
        return noise - z
    if prediction_target == "epsilon":
        return noise
    if prediction_target == "v_prediction":
        alphas = getattr(noise_scheduler, "alphas_cumprod", None)
        if alphas is None:
            raise NotImplementedError(
                "prediction_target 'v_prediction' needs a scheduler with "
                "alphas_cumprod (DDPM-style); flow schedulers do not have one."
            )
        idx = timesteps.round().long().clamp(0, alphas.shape[0] - 1)
        abar = alphas.to(z.device, torch.float32)[idx]
        abar = abar.view(-1, *([1] * (z.ndim - 1)))
        return abar.sqrt() * noise.float() - (1 - abar).sqrt() * z.float()
    raise KeyError(
        f"Unknown prediction_target {prediction_target!r} (known: "
        "flow_velocity, epsilon, v_prediction)"
    )


# ---------------------------------------------------------------------------
# Public loss
# ---------------------------------------------------------------------------

def compute_diffusers_loss(
    backbone: torch.nn.Module,
    noise_scheduler,
    z: torch.Tensor,
    cond: ConditioningBatch,
    timesteps: torch.Tensor,
    *,
    spec: TrainBaseSpec,
    noise: torch.Tensor = None,
    slice_size: int = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """One flow-matching/diffusion forward pass through a spec-selected
    backbone.

    Supports 4D latents (B, C, H, W) for images and 5D (B, C, F, H, W) for
    video. Returns ``(loss_full, model_pred, target)`` with loss_full the
    unreduced per-element MSE (same shape as z), mirroring
    ``compute_sana_loss`` exactly so the delegation in core/loss_sana.py is
    bit-compatible.
    """
    assert z.ndim in (4, 5), f"Expected 4D (image) or 5D (video) latents, got shape {z.shape}"

    if slice_size is not None:
        results_loss, results_pred, results_target = [], [], []
        for slice_start in range(0, z.shape[0], slice_size):
            slice_end = slice_start + slice_size
            batch_slice = slice(slice_start, slice_end)
            loss_s, pred_s, target_s = compute_diffusers_loss(
                backbone=backbone,
                noise_scheduler=noise_scheduler,
                z=z[batch_slice],
                cond=cond.slice(batch_slice),
                timesteps=timesteps[batch_slice],
                spec=spec,
                noise=noise[batch_slice] if noise is not None else None,
                slice_size=None,
            )
            results_loss.append(loss_s)
            results_pred.append(pred_s)
            results_target.append(target_s)
        return (torch.cat(results_loss, dim=0),
                torch.cat(results_pred, dim=0),
                torch.cat(results_target, dim=0))

    forward_fn = _forward_fn_for(spec)

    if noise is None:
        noise = torch.randn_like(z)

    # Noise via the shared training scheduler path:
    # TrainFlowMatchEulerDiscreteScheduler.add_noise → scale_noise
    #   z_t = (1 - σ) · z₀  +  σ · ε
    noisy_z = noise_scheduler.add_noise(z, noise, timesteps)
    stage_dump.dump_stage(noisy_z, Stage.NOISY_LATENTS)

    # Probe inputs before entering the backbone
    _log_tensor_stats("z", z)
    _log_tensor_stats("noisy_z", noisy_z)
    _log_tensor_stats("y", cond.embeds)

    with torch.autocast('cuda', dtype=torch.bfloat16):
        model_pred = forward_fn(backbone, noisy_z, cond, timesteps)

    _log_tensor_stats("model_pred", model_pred)
    stage_dump.dump_stage(model_pred, Stage.MODEL_PRED)

    target = _prediction_target(noise_scheduler, spec.prediction_target, z, noise, timesteps)

    loss_full = F.mse_loss(model_pred.float(), target.float(), reduction='none')
    stage_dump.dump_stage(target, Stage.LOSS_TARGET)
    stage_dump.dump_stage(loss_full, Stage.LOSS_TARGET, sub="loss")
    return loss_full, model_pred, target


def compute_diffusers_dpo_loss(
    policy_backbone: torch.nn.Module,
    reference_backbone: torch.nn.Module,
    noise_scheduler,
    z_good: torch.Tensor,
    z_bad: torch.Tensor,
    cond: ConditioningBatch,
    timesteps: torch.Tensor,
    noise: torch.Tensor,
    *,
    spec: TrainBaseSpec,
    beta: float = 0.1,
    slice_size: int = None,
    model_pred_good: torch.Tensor = None,
    target_good: torch.Tensor = None,
    signal_clip: float = 3.0,
) -> Tuple[torch.Tensor, dict]:
    """Diffusion-DPO loss over any spec-driven base (generalized from
    ``compute_sana_dpo_loss``; identical math on (loss_1d, info)).

    Trains the policy model to prefer good samples over bad ones; the frozen
    reference (usually the EMA backbone) provides the baseline errors.
    """
    if slice_size is not None:
        results_loss = []
        results_info = {k: [] for k in ("dpo_signal", "err_policy_good", "err_policy_bad",
                                         "err_ref_good", "err_ref_bad")}
        for start in range(0, z_good.shape[0], slice_size):
            end = start + slice_size
            batch_slice = slice(start, end)
            loss_s, info_s = compute_diffusers_dpo_loss(
                policy_backbone, reference_backbone, noise_scheduler,
                z_good[batch_slice], z_bad[batch_slice],
                cond.slice(batch_slice),
                timesteps[batch_slice], noise[batch_slice],
                spec=spec,
                beta=beta, slice_size=None,
                model_pred_good=model_pred_good[batch_slice] if model_pred_good is not None else None,
                target_good=target_good[batch_slice] if target_good is not None else None,
                signal_clip=signal_clip,
            )
            results_loss.append(loss_s)
            for k in results_info:
                results_info[k].append(info_s[k])
        return (torch.cat(results_loss, dim=0),
                {k: torch.cat(v, dim=0) for k, v in results_info.items()})

    def _forward(backbone, z, no_grad: bool):
        ctx = torch.no_grad() if no_grad else nullcontext()
        with ctx:
            return compute_diffusers_loss(
                backbone, noise_scheduler, z, cond, timesteps, spec=spec, noise=noise,
            )

    # Policy forward on good images — reuse if caller already computed it
    if model_pred_good is not None:
        pred_policy_good = model_pred_good
    else:
        _, pred_policy_good, target_good = _forward(policy_backbone, z_good, no_grad=False)

    # Policy forward on bad images
    _, pred_policy_bad, target_bad = _forward(policy_backbone, z_bad, no_grad=False)

    # Reference forward on good + bad images (frozen, no grad)
    _, pred_ref_good, _ = _forward(reference_backbone, z_good, no_grad=True)
    _, pred_ref_bad, _ = _forward(reference_backbone, z_bad, no_grad=True)

    # Per-sample MSE errors (reduce over spatial dims)
    spatial_dims = list(range(1, z_good.ndim))

    err_policy_good = F.mse_loss(pred_policy_good.float(), target_good.float(),
                                 reduction='none').mean(dim=spatial_dims)
    err_policy_bad = F.mse_loss(pred_policy_bad.float(), target_bad.float(),
                                reduction='none').mean(dim=spatial_dims)
    err_ref_good = F.mse_loss(pred_ref_good.float(), target_good.float(),
                              reduction='none').mean(dim=spatial_dims)
    err_ref_bad = F.mse_loss(pred_ref_bad.float(), target_bad.float(),
                             reduction='none').mean(dim=spatial_dims)

    # DPO signal and loss
    dpo_signal = -beta * ((err_policy_good - err_ref_good) - (err_policy_bad - err_ref_bad))
    # Clamp to prevent DPO collapse from extreme preference margins.
    dpo_signal = torch.clamp(dpo_signal, min=-signal_clip, max=signal_clip)
    loss_1d = -F.logsigmoid(dpo_signal)

    info = {
        "dpo_signal": dpo_signal.detach(),
        "err_policy_good": err_policy_good.detach(),
        "err_policy_bad": err_policy_bad.detach(),
        "err_ref_good": err_ref_good.detach(),
        "err_ref_bad": err_ref_bad.detach(),
    }
    return loss_1d, info
