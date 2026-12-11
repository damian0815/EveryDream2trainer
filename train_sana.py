"""
train_sana.py — Backwards-compatible SANA training wrapper around train_diffusers.py.

Preserves all existing CLI/JSON flags (including s78 SANA-video parity defaults
and comparison-harness flags) and re-exports helpers imported by existing tests.
For new configs and non-SANA modern diffusers models, prefer ``train_diffusers.py``.
"""
import argparse
import logging
import traceback
from argparse import Namespace

import torch

from core.flow_match_model import TrainFlowMatchEulerDiscreteScheduler
from core.latents import encode_latents as _generic_encode_latents
from core.loss_sana import compute_sana_loss
from core.step import get_uniform_timesteps, repeat_with_oom_handling
from data.every_dream_validation import EveryDreamValidator, ValidationStepResult
from model.bases import spec_for
from model.sana_text_encoder import encode_prompts
from model.sana_training_model import load_sana_model, save_sana_model
from train_diffusers import (
    _add_diffusers_args,
    _build_diffusers_validator,
    _draw_stratified_timesteps,
    _maybe_dump_sigma_schedule,
    _parse_fixed_timesteps,
    _record_param_drift as _generic_record_param_drift,
    _setup_diffusers_args,
    main_diffusers,
    train_diffusers_loop,
    train_diffusers_step,
)
from utils.train_args import parse_train_args

# Re-exported aliases for backwards compatibility with existing callers/tests
train_sana_step = train_diffusers_step


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main_sana() -> None:
    """Parse SANA CLI/JSON args, translate to generic diffusers args, and run."""
    args = parse_sana_args()
    spec = spec_for("sana-video" if getattr(args, "is_video", False) else "sana")
    main_diffusers(args=args, spec=spec)


# ---------------------------------------------------------------------------
# Argument parsing & s78 flag translation
# ---------------------------------------------------------------------------

def _add_sana_args(parser: argparse.ArgumentParser) -> None:
    """Register generic diffusers args plus legacy --sana_* compatibility flags."""
    _add_diffusers_args(parser)

    # SANA historical defaults & comparison-harness / s78 parity flags
    parser.add_argument(
        "--sana_video_latent_norm", type=str, default="wan", choices=["none", "wan"],
        help="Video-mode VAE latent scaling: 'wan' (default, official) or 'none' (pre-fix repro).",
    )
    parser.add_argument(
        "--sana_flow_shift", type=float, default=None,
        help="Rebuild training timestep/sigma grid with this flow shift (default: 3.0 video, None image).",
    )
    parser.add_argument(
        "--sana_video_vae_dtype", type=str, default="bf16", choices=["bf16", "fp32"],
        help="Video-mode VAE dtype: 'bf16' (default) or 'fp32' (true-fp32 Wan VAE reload).",
    )
    parser.add_argument(
        "--sana_latent_sample", type=str, default=None, choices=["sample", "mode"],
        help="VAE posterior draw (default: 'mode' in video mode, 'sample' in image mode).",
    )
    parser.add_argument(
        "--sana_fixed_timesteps", type=str, default=None,
        help="Comma-separated timestep indices replacing random draws (harness parity).",
    )
    parser.add_argument(
        "--sana_dump_dir", type=str, default=None,
        help="Directory to persist effective post-shift sigma/timestep schedule.",
    )
    parser.add_argument(
        "--sana_harness_video_frames", type=str, default="ed", choices=["ed", "official"],
        help="Video frame selection + resize path ('ed' or 'official').",
    )
    parser.add_argument(
        "--sana_harness_noise_seed", type=int, default=None,
        help="Deterministic noise generator seed for comparison harness parity.",
    )
    parser.add_argument(
        "--sana_harness_no_tf32", action="store_true",
        help="Disable TF32 for cuDNN convs and CUDA matmuls (harness parity).",
    )


def _setup_sana_args(args: Namespace) -> Namespace:
    """Translate --sana_* flags to generic train_diffusers args, preserving s78 defaults."""
    is_video = bool(getattr(args, "is_video", False))

    # Default --base to sana / sana-video unless explicitly overridden
    if not getattr(args, "base", None):
        args.base = "sana-video" if is_video else "sana"

    # s78 video/image parity defaults
    if is_video:
        if getattr(args, "sana_latent_sample", None) is None:
            args.sana_latent_sample = "mode"
        if getattr(args, "sana_flow_shift", None) is None:
            args.sana_flow_shift = 3.0
    elif getattr(args, "sana_latent_sample", None) is None:
        args.sana_latent_sample = "sample"

    # Translate --sana_* flags -> generic train_diffusers args
    if is_video:
        norm = getattr(args, "sana_video_latent_norm", "wan")
        args.latent_norm = "wan_channel_norm" if norm == "wan" else norm
    elif getattr(args, "latent_norm", None) is None:
        args.latent_norm = "scaling_factor"

    if getattr(args, "flow_shift", None) is None:
        args.flow_shift = args.sana_flow_shift
    if getattr(args, "latent_sample", None) is None:
        args.latent_sample = args.sana_latent_sample
    if getattr(args, "vae_dtype", None) is None:
        args.vae_dtype = getattr(args, "sana_video_vae_dtype", "bf16")

    if getattr(args, "sana_fixed_timesteps", None) is not None:
        if isinstance(args.sana_fixed_timesteps, str):
            args.sana_fixed_timesteps = _parse_fixed_timesteps(
                args.sana_fixed_timesteps, "--sana_fixed_timesteps"
            )
        if getattr(args, "fixed_timesteps", None) is None:
            args.fixed_timesteps = args.sana_fixed_timesteps

    if getattr(args, "dump_sigma_dir", None) is None and getattr(args, "sana_dump_dir", None):
        args.dump_sigma_dir = args.sana_dump_dir
    if getattr(args, "sana_harness_video_frames", "ed") == "official":
        args.harness_video_frames = "official"
    if getattr(args, "harness_noise_seed", None) is None and getattr(args, "sana_harness_noise_seed", None) is not None:
        args.harness_noise_seed = args.sana_harness_noise_seed
    if getattr(args, "sana_harness_no_tf32", False):
        args.harness_no_tf32 = True

    args, _spec = _setup_diffusers_args(args)
    return args


def parse_sana_args() -> Namespace:
    """Parse CLI / JSON config args for SANA training."""
    args = parse_train_args(
        description="Train SANA model with EveryDream2 infrastructure",
        extra_args_fn=_add_sana_args,
        require_resume_ckpt=False,
    )
    return _setup_sana_args(args)


# ---------------------------------------------------------------------------
# Compatibility helpers for existing tests & callers
# ---------------------------------------------------------------------------

def _record_param_drift(model, global_step: int, log_writer, logdir) -> dict:
    """Backwards-compatible wrapper accepting legacy SimpleNamespace(transformer=...) mocks."""
    if getattr(model, "spec", None) is None and not hasattr(model, "backbone"):
        model.backbone = model.transformer
    return _generic_record_param_drift(model, global_step, log_writer, logdir)


def _encode_latents(
    model,
    images: torch.Tensor,
    device: torch.device,
    slice_size: int = None,
    video_latent_norm: str = "none",
    latent_sample: str = "sample",
) -> torch.Tensor:
    """Backwards-compatible wrapper around core/latents.py::encode_latents."""
    if getattr(model, "spec", None) is None:
        model.spec = spec_for("sana-video" if getattr(model, "is_video", False) else "sana")
    if getattr(model, "is_video", False):
        norm_override = "wan_channel_norm" if video_latent_norm == "wan" else video_latent_norm
    else:
        norm_override = "scaling_factor"
    return _generic_encode_latents(
        model,
        images,
        device,
        slice_size=slice_size,
        latent_norm_override=norm_override,
        latent_sample_override=latent_sample,
    )


def _build_sana_validator(
    args: Namespace,
    image_source_items: list,
    model,
    log_writer,
):
    spec = getattr(model, "spec", None) or spec_for("sana-video" if getattr(args, "is_video", False) else "sana")
    return _build_diffusers_validator(
        args=args,
        spec=spec,
        image_source_items=image_source_items,
        model=model,
        log_writer=log_writer,
    )


def _run_sana_validation(
    validator: EveryDreamValidator,
    model,
    global_step: int,
    args: Namespace,
    device: torch.device,
    sample_generator,
    context_label: str,
) -> None:
    """Execute one SANA validation pass (preserves train_sana.encode_prompts patch seam)."""
    val_slice_size = args.forward_slice_size[0] if args.forward_slice_size else args.batch_size

    def get_conditioning(captions: list[str], _batch: dict):
        model.load_textenc_to_device(device)
        y, y_mask = repeat_with_oom_handling(
            initial_slice_size=val_slice_size,
            callback=lambda sz: encode_prompts(
                model.tokenizer,
                model.text_encoder,
                captions,
                device,
                max_sequence_length=model.max_sequence_length,
                complex_human_instruction=model.complex_human_instruction or None,
                dtype=model.dtype,
                slice_size=sz,
            ),
            oom_log_info="OOM SANA validation text encoder encode",
        )
        if args.offload_text_encoder:
            model.load_textenc_to_device("cpu")
        return y, y_mask

    def get_prediction_and_target(image: torch.Tensor, conditioning) -> ValidationStepResult:
        y, y_mask = conditioning
        batch_size = image.shape[0]
        timesteps = get_uniform_timesteps(
            batch_size=batch_size,
            batch_share_timesteps=False,
            device=device,
            timesteps_ranges=[(args.timestep_start, args.timestep_end)] * batch_size,
        )
        timesteps = TrainFlowMatchEulerDiscreteScheduler.get_shifted_timesteps(
            timesteps, model.noise_scheduler.timesteps
        ).to(device)

        model.load_vae_to_device(device)
        latents = repeat_with_oom_handling(
            initial_slice_size=val_slice_size,
            callback=lambda sz: _encode_latents(
                model,
                image,
                device,
                slice_size=sz,
                video_latent_norm=args.sana_video_latent_norm,
                latent_sample=args.sana_latent_sample,
            ),
            oom_log_info="OOM SANA validation VAE encode",
        )
        if args.offload_vae:
            model.load_vae_to_device("cpu")

        noise = torch.randn_like(latents)
        noisy_latents = model.noise_scheduler.add_noise(latents, noise, timesteps)
        _, model_pred, target = repeat_with_oom_handling(
            initial_slice_size=val_slice_size,
            callback=lambda sz: compute_sana_loss(
                model.transformer,
                model.noise_scheduler,
                latents,
                y,
                y_mask,
                timesteps,
                noise=noise,
                slice_size=sz,
            ),
            oom_log_info="OOM SANA validation transformer forward",
        )
        return ValidationStepResult(
            model_pred=model_pred,
            target=target,
            timesteps=timesteps,
            noisy_latents=noisy_latents,
        )

    def make_inference_pipe():
        return sample_generator.create_inference_pipe(
            model_being_trained=model,
            diffusers_scheduler_config=model.noise_scheduler.config,
        )

    try:
        validator.do_validation(
            model=model,
            global_step=global_step,
            get_model_prediction_and_target_callable=get_prediction_and_target,
            pipe_factory=make_inference_pipe,
            get_conditioning_callable=get_conditioning,
        )
    except Exception as ex:
        logging.error(f"Validation failed during {context_label}, continuing anyway. Exception: {ex}")
        traceback.print_exc()


def train_sana_loop(*args, **kwargs) -> None:
    """Delegate to train_diffusers_loop while honoring train_sana patch seams."""
    kwargs.setdefault("step_fn", train_sana_step)
    kwargs.setdefault("save_fn", save_sana_model)
    kwargs.setdefault("validate_fn", _run_sana_validation)
    train_diffusers_loop(*args, **kwargs)


if __name__ == "__main__":
    main_sana()
