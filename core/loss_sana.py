"""
SANA flow-matching training loss — thin delegate over core/loss_diffusers.py
(bd EveryDream2trainer-s6t.3).

The implementation now lives in the generic, spec-driven loss module; these
two functions keep their exact historical public signatures so train_sana.py,
tests, and any scripts importing them stay unchanged. Each wraps (y, y_mask)
in a ConditioningBatch and pins the dispatch tables to the SANA spec
(``forward_adapter='sana'``, ``prediction_target='flow_velocity'`` — identical
for SANA image and video).

Timestep sampling is handled upstream by get_multirank_stratified_random_timesteps()
(core/loss.py) + TrainFlowMatchEulerDiscreteScheduler.get_shifted_timesteps()
(core/flow_match_model.py), matching the SD2/SDXL flow-matching training path.

Theory
------
Flow matching forward process:

    z_t = (1 - σ) · z₀  +  σ · ε       ε ~ N(0, I),  σ ∈ [0, 1]

Transformer is trained to predict the velocity  v = ε − z₀:

    loss = MSE(transformer(z_t, timestep=t), ε − z₀)

where t is the float timestep value (σ · T or shift-adjusted equivalent) returned
by TrainFlowMatchEulerDiscreteScheduler.get_shifted_timesteps().
"""
from __future__ import annotations

from typing import Tuple

import torch

from core.conditioning import ConditioningBatch
from core.loss_diffusers import compute_diffusers_dpo_loss, compute_diffusers_loss
from model.bases import spec_for


def _sana_spec():
    # sana and sana-video share forward_adapter / prediction_target; the image
    # row is the canonical key for the loss dispatch.
    return spec_for("sana")


def compute_sana_loss(
    transformer: torch.nn.Module,
    noise_scheduler,
    z: torch.Tensor,
    y: torch.Tensor,
    y_mask: torch.Tensor,
    timesteps: torch.Tensor,
    noise: torch.Tensor = None,
    slice_size: int = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    One flow-matching forward pass through the SANA transformer.

    Supports both 4D latents (B, C, H, W) for images and 5D latents
    (B, C, F, H, W) for video.

    Args:
        transformer     : SanaTransformer2DModel or SanaVideoTransformer3DModel
        noise_scheduler : TrainFlowMatchEulerDiscreteScheduler — used for noising.
        z               : Clean VAE latents,  shape (B, C, H, W) or (B, C, F, H, W).
        y               : Text embeddings,    shape (B, N, C_text).
        y_mask          : Attention mask,     shape (B, N).
        timesteps       : Float timestep values, shape (B,) — produced by
                          TrainFlowMatchEulerDiscreteScheduler.get_shifted_timesteps().
        slice_size      : Max size of internal processing batch slices (saves VRAM)

    Returns:
        Tuple of (loss_1d, model_pred, target).
        loss  : full loss, shape (B, C, H, W) or (B, C, F, H, W).
        model_pred: model prediction, same shape as z.
        target   : flow-matching target (noise - z), same shape as z.
    """
    cond = ConditioningBatch(embeds=y, mask=y_mask)
    return compute_diffusers_loss(
        transformer, noise_scheduler, z, cond, timesteps,
        spec=_sana_spec(), noise=noise, slice_size=slice_size,
    )


def compute_sana_dpo_loss(
    policy_transformer: torch.nn.Module,
    reference_transformer: torch.nn.Module,
    noise_scheduler,
    z_good: torch.Tensor,
    z_bad: torch.Tensor,
    y: torch.Tensor,
    y_mask: torch.Tensor,
    timesteps: torch.Tensor,
    noise: torch.Tensor,
    beta: float = 0.1,
    slice_size: int = None,
    model_pred_good: torch.Tensor = None,
    target_good: torch.Tensor = None,
    signal_clip: float = 3.0,
) -> Tuple[torch.Tensor, dict]:
    """
    Diffusion-DPO loss for SANA flow-matching.

    Trains the policy model to prefer good images over bad images using paired
    preference data. The reference model (frozen EMA) provides a baseline.

    Args:
        policy_transformer   : trainable transformer
        reference_transformer: frozen EMA transformer (no grad)
        noise_scheduler      : TrainFlowMatchEulerDiscreteScheduler
        z_good               : clean VAE latents for good images, (n, C, H, W)
        z_bad                : clean VAE latents for bad images,  (n, C, H, W)
        y                    : text embeddings,     (n, N, C_text)
        y_mask               : attention mask,      (n, N)
        timesteps            : float timesteps,     (n,)
        noise                : shared noise tensor, (n, C, H, W)
        beta                 : DPO temperature/scale factor
        slice_size           : max samples per forward slice (saves VRAM)
        model_pred_good      : precomputed policy-good prediction (avoids duplicate forward)
        target_good          : precomputed velocity target for good images

    Returns:
        (loss_1d, info) where loss_1d is shape (n,) and info is a dict of diagnostics.
    """
    cond = ConditioningBatch(embeds=y, mask=y_mask)
    return compute_diffusers_dpo_loss(
        policy_transformer, reference_transformer, noise_scheduler,
        z_good, z_bad, cond, timesteps, noise,
        spec=_sana_spec(),
        beta=beta, slice_size=slice_size,
        model_pred_good=model_pred_good, target_good=target_good,
        signal_clip=signal_clip,
    )
