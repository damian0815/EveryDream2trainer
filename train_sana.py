"""
train_sana.py — SANA model training entry point for EveryDream2trainer.

Uses 🤗 diffusers for all model components (SanaPipeline, SanaTransformer2DModel,
AutoencoderDC, FlowMatchEulerDiscreteScheduler).  No SANA repo clone required.

Reuses:
  - run_accumulation_loop() from core/step.py  (nibble/accumulation/backward/optimizer step)
  - EveryDreamBatch / DataLoaderMultiAspect    (data loading, aspect-ratio bucketing)
  - EveryDreamOptimizer                        (AdamW, CAME, Prodigy, ...)
  - utils/train_args.py                        (shared CLI / JSON config parser)
  - utils/inference_context.py                 (eval/train guard during sample generation)
  - SampleGenerator                            (sample generation, TensorBoard logging)
"""
import argparse
import contextlib
import gc
import copy
import hashlib
import logging
import os
import random
import re
import time
import traceback
from argparse import Namespace

import numpy as np
import safetensors
from colorama import Fore, Style
from diffusers import AutoencoderKLWan
from tqdm.auto import tqdm

import torch
import torch.nn.functional as F
from torch.utils.tensorboard import SummaryWriter
from accelerate.utils import set_seed

import data.aspects as aspects_module
from data.resolve_items import resolve_image_source_items
from core.semaphore_files import (check_semaphore_file_and_unlink, WANT_SAMPLES_SEMAPHORE_FILE,
                                  WANT_VALIDATION_SEMAPHORE_FILE,
                                  SAVE_FULL_SEMAPHORE_FILE, SAVE_FULL_AND_STOP_SEMAPHORE_FILE, STOP_SEMAPHORE_FILE,
                                  SAVE_FULL_WITH_OPTIMIZER_SEMAPHORE_FILE,
                                  SAVE_FULL_WITH_OPTIMIZER_AND_STOP_SEMAPHORE_FILE,
                                  PAUSE_TRAINING_SEMAPHORE_FILE, RESUME_TRAINING_SEMAPHORE_FILE,
                                  WANT_SAMPLES_OTHEREMA_SEMAPHORE_FILE)
from utils.distributed import barrier as dist_barrier
from utils.model_offload import unload_model_for_pause, reload_model_for_resume
from utils import stage_dump
from utils.stage_dump import Stage
from core.step import (run_accumulation_loop, repeat_with_oom_handling, _dump_memory_snapshot,
                       pause_memory_history, compute_train_process_01, get_uniform_timesteps)
from core.step import get_best_match_resolution, choose_effective_batch_size
from core.loss import get_multirank_stratified_random_timesteps, build_self_flow_latents, apply_negative_loss_hinge
from core.loss_sana import compute_sana_loss, compute_sana_dpo_loss
from core.self_flow import get_self_flow_modules, compute_self_flow_loss
from core.teacher_lambda import get_teacher_lambda
from core.noise_permutation import do_hungarian_noise_permutation, matched_noise_errors
from core.flow_match_model import TrainFlowMatchEulerDiscreteScheduler
from core.log import setup_local_logger, log_args, do_log_step, do_log_step_optimizer, append_epoch_log, LogData
from data.dataset import select_caption_variants
from data.every_dream_validation import EveryDreamValidator, ValidationStepResult
from model.bases import VALID_QUANT_MODES
from model.sana_training_model import SanaTrainingModel, _is_dispatched, load_sana_model, save_sana_model
from model.sana_text_encoder import encode_prompts, encode_null_prompt
from model.training_model import TrainingVariables, find_last_checkpoint, find_last_lora, get_use_ema_decay_training
from model.ema import update_ema, update_ema_disk
from core.lora import init_lora_ema, update_lora_ema
from optimizer.optimizers import EveryDreamOptimizer
from utils.sample_generator import SampleGenerator
from core.sample_generation import generate_samples
from utils.train_args import parse_train_args

import json
from plugins.plugins import PluginRunner, load_plugin

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _trim_to_actual_length(embeds: torch.Tensor, mask: torch.Tensor):
    """Trim embeds (B, N, C) and mask (B, N) to the longest actual
    sequence length in the batch, discarding trailing padding.

    Finds the index of the last non-pad token rather than just counting,
    to be safe against hypothetical mask gaps.
    """
    indices = torch.arange(mask.shape[1], device=mask.device).unsqueeze(0)
    max_actual = (indices * mask).max().item() + 1
    if max_actual < embeds.shape[1]:
        embeds = embeds[:, :max_actual, :]
        mask = mask[:, :max_actual]
    return embeds, mask


# ---------------------------------------------------------------------------
# Argument parsing
# ---------------------------------------------------------------------------

def _add_sana_args(parser) -> None:
    """Adds SANA-specific arguments on top of the shared EveryDream2 arg parser."""
    # Note: required=False here because the value may be supplied via --config JSON.
    # _setup_sana_args() validates that model_id is present.
    parser.add_argument("--model_id", type=str, default=None,
                        help="HuggingFace hub model ID/local path, e.g. "
                             "Efficient-Large-Model/SANA1.5_1.6B_1024px_diffusers")
    parser.add_argument("--teacher_model_id", type=str, default=None,
                        help="HuggingFace hub model ID/local path for teacher transformer (if different to main training model)")
    parser.add_argument("--resume_from", type=str, default=None,
                        help="Path to a saved transformer .safetensors checkpoint to resume from")
    parser.add_argument("--save_every", type=int, default=1000,
                        help="Save transformer weights every N optimizer steps")
    parser.add_argument("--max_sequence_length", type=int, default=300,
                        help="Gemma token budget (default: 300)")
    parser.add_argument("--te_quantization", type=str, default='none', choices=list(VALID_QUANT_MODES),
                        help="Quantization for the gemma text encoder. Bare int8/int4 use "
                             "bitsandbytes; torchao_int8/int4/fp8 use TorchAO weight-only")
    parser.add_argument("--pipeline_max_memory", type=str, default=None,
                        help="Explicit memory budget for quantized pipeline placement, forwarded to "
                             "from_pretrained(max_memory=...). Bare size sets the CPU budget ('40GiB'); "
                             "JSON maps devices: '{\"cpu\": \"40GiB\", \"0\": \"15GiB\"}'. Use on small-RAM "
                             "hosts so 'balanced' dispatch does not CPU-offload (where bitsandbytes "
                             "modules crash on meta quant-state, bd 955)")

    # Video training arguments
    parser.add_argument("--is_video", action="store_true",
                        help="Enable video training mode using SanaVideoPipeline")
    parser.add_argument("--video_frames", type=int, default=81,
                        help="Number of frames to extract per video")
    parser.add_argument("--video_fps", type=int, default=16,
                        help="Target FPS for the video")
    parser.add_argument("--default_motion_score", type=int, default=30,
                        help="Default motion score appended to captions")

    # DPO arguments
    parser.add_argument("--dpo_beta", type=float, default=0.1,
                        help="DPO temperature/scale factor")
    parser.add_argument("--dpo_signal_clip", type=float, default=10.0,
                        help="Clamp DPO preference signal to [-clip, clip] to prevent collapse (default: 10.0)")
    parser.add_argument("--dpo_reference", type=str, default=None,
                        help="Frozen reference for DPO: path to a transformer safetensors file, or 'frozen' "
                             "(snapshot of the model at training start). If unset, the EMA is used.")

    # Comparison-harness overrides for the SANA video corruption investigation
    # (beads 2up/2up.2), now carrying the s78 FIX.
    #
    # THREE of these default to the official-matching values in SANA VIDEO mode,
    # because the shipped (un-normalized / posterior-sample / shift-1.0) latent path is
    # the confirmed cause of sana video training corrupting over time (bd g12, evidence
    # chain g12.1/g12.4r2/g12.6/g12.8):
    #   --sana_video_latent_norm wan   (flipped outright: its consumer is video-only)
    #   --sana_latent_sample     mode  (video mode only — see _setup_sana_args gate)
    #   --sana_flow_shift        3.0   (video mode only — see _setup_sana_args gate)
    # The last two keep None as an argparse sentinel so IMAGE mode is untouched: both
    # flags also have image-mode consumers (train_sana.py _encode_latents, model/
    # sana_training_model.py set_training_shift) and image training is proven stable at
    # shipped behavior (bd g12.1 image control).
    # To reproduce the pre-fix (broken-as-shipped) VIDEO pipeline for the investigation
    # runs, pass explicitly:
    #   --sana_video_latent_norm none --sana_latent_sample sample --sana_flow_shift 1.0
    # Ground truth: debug/sana_ref/ (NVlabs/Sana commit 890e5000edb08ffbdaab3e5b0d6fbe25a8b2b3b7).
    parser.add_argument("--sana_video_latent_norm", type=str, default="wan", choices=["none", "wan"],
                        help="Video-mode VAE latent scaling. 'wan' (default, official): per-channel "
                             "(z - latents_mean) / latents_std from the Wan VAE config (upstream "
                             "diffusion/model/wan/vae.py WanVAE scale=[mean, 1/std], vendored in "
                             "debug/sana_ref/vae_wan_encode.py). Applies to video mode only — the "
                             "consumer sits inside 'if model.is_video'. 'none' is the legacy "
                             "broken-as-shipped no-op scale 1.0 (the AttributeError path on "
                             "AutoencoderKLWan's missing scaling_factor); kept selectable to "
                             "reproduce bd g12.1/g12.4.")
    parser.add_argument("--sana_flow_shift", type=float, default=None,
                        help="Rebuild the training timestep/sigma grid with this fixed flow shift. "
                             "Default None resolves to 3.0 in VIDEO mode (official video TRAINING "
                             "value — configs/sana_video_config/Sana_2000M_480px_AdamW_fsdp.yaml, "
                             "vendored in debug/sana_ref/timestep_shift_and_loss.py; 8.0 is the HF "
                             "inference value) and to shipped behavior in IMAGE mode (no rebuild, so "
                             "shift=1.0 because FlowMatchEuler drops the repo-shipped scheduler "
                             "flow_shift — doc/SANA_VIDEO_DEBUG.md §3). Pass --sana_flow_shift 1.0 to "
                             "reproduce the pre-fix video grid, or any value to override both modes.")
    parser.add_argument("--sana_video_vae_dtype", type=str, default="bf16", choices=["bf16", "fp32"],
                        help="Video-mode VAE dtype. Default 'bf16' (whole pipeline loads bf16) is the "
                             "shipped behavior and STAYS the default: the bf16 VAE is not the "
                             "corruption driver — g12.6 was clean at bf16 with the parity flags, "
                             "g12.4r2 corrupts with fp32 alone, g12.8 is statistically identical with "
                             "fp32 added. 'fp32' remains selectable for official correctness (config "
                             "yaml vae weight_dtype: float32) and re-loads AutoencoderKLWan from the "
                             "model dir in true float32, because a cast of the bf16-loaded weights "
                             "cannot undo the load-time rounding (bd 2up.3/D4b). It is guaranteed "
                             "loud: _ensure_video_vae_fp32 raises instead of silently leaving a bf16 "
                             "VAE in place (bd g12.7).")
    parser.add_argument("--sana_latent_sample", type=str, default=None, choices=["sample", "mode"],
                        help="VAE posterior draw. Default None resolves to 'mode' in VIDEO mode and "
                             "'sample' in IMAGE mode (see the _setup_sana_args gate). 'mode' is the "
                             "deterministic posterior mean that official training gets — WanVAE.encode "
                             "returns mu and never samples (debug/sana_ref/vae_wan_encode.py); 'sample' "
                             "is shipped behavior (seeded via --seed). Kept image-safe because this flag "
                             "is consumed before the is_video branch in _encode_latents. Pass either "
                             "value explicitly to override.")
    parser.add_argument("--sana_fixed_timesteps", type=str, default=None,
                        help="Comma-separated timestep indices (0..num_train_timesteps-1) that "
                             "deterministically replace the stratified/uniform draws, cycling per "
                             "draw. Harness parity only; official draws random uniform-in-sigma "
                             "(upstream train_video_scripts/train_video_ivjoint.py train step, "
                             "vendored in debug/sana_ref/timestep_shift_and_loss.py).")
    parser.add_argument("--sana_dump_dir", type=str, default=None,
                        help="Directory for the 1:1 comparison harness's stage dumps "
                             "(doc/SANA_VIDEO_DEBUG.md §1). When set, the effective post-shift "
                             "sigma/timestep schedule is saved and logged at startup. Default: off.")
    parser.add_argument("--param_drift_every", type=int, default=0,
                        help="Every N optimizer steps, log aggregate L2/mean/max norms of the "
                             "trainable transformer tensors to tensorboard (param_drift/*) and to "
                             "param_drift.csv in the logdir. Detects slow bf16 master-weight blowup "
                             "(bd g12.1 failure-signature capture). 0 (default) = off, zero cost.")
    parser.add_argument("--debug_dump_dir", type=str, default=None,
                        help="Comparison-harness 10-stage tensor dumps (bead 2up.3, "
                             "utils/stage_dump.py): writes <dir>/ours/NN_<stage>[_sub]_KKKK.pt + "
                             ".json sidecars. Capped at 8 dumps per (stage,sub) — frame tensors are "
                             "~100MB each. Never touches RNG or training behavior; no-op unset.")
    parser.add_argument("--sana_harness_video_frames", type=str, default="ed", choices=["ed", "official"],
                        help="Video frame selection + resize path. Default 'ed' is shipped behavior "
                             "(1 s offset, linspace resample + time jitter, triangular aspect trim, "
                             "cv2-uint8 resize). 'official' (harness parity): first N consecutive "
                             "decoded frames from t=0 + official resize_crop_to_fill on float pixels — "
                             "upstream diffusion/data/transforms.py read_video_from_path (pinned "
                             "890e5000), vendored in debug/sana_ref/video_dataset_frames.py.")
    parser.add_argument("--sana_harness_noise_seed", type=int, default=None,
                        help="When set (harness only), the training noise draw comes from a fresh "
                             "torch.Generator seeded with this value instead of the global RNG stream, "
                             "so the official-side runner (debug/sana_ref/run_official_step.py) can "
                             "reproduce the SAME draw shape-for-shape. Default None = shipped "
                             "randn_like on the global stream.")
    parser.add_argument("--sana_harness_no_tf32", action="store_true",
                        help="Harness-only: disable TF32 for cudnn convs + cuda matmuls so fp32 "
                             "stage dumps compare exact pipeline math instead of per-process cuDNN "
                             "algo-selection variance (bd 2up.3 found ~7e-3 mu diffs from this at "
                             "identical inputs/weights). Default off = shipped backend flags.")


def _setup_sana_args(args: Namespace) -> Namespace:
    """
    Fills in SANA-specific derived fields and overrides shared defaults that
    don't make sense for SANA (e.g. text encoder is always frozen).
    """
    # SANA text encoder is Gemma — always frozen
    args.disable_textenc_training = True

    # --model_id is required; may come from CLI or from --config JSON
    if not getattr(args, 'model_id', None):
        raise ValueError("--model_id is required (pass on CLI or via --config JSON)")

    # s78 FIX: resolve the two video-parity defaults that are gated on the mode, so a
    # flagless sana VIDEO run trains on official latents (bd g12 root cause) while a
    # flagless sana IMAGE run stays bit-identical to the proven-stable shipped behavior
    # (bd g12.1 image control). Gating happens here rather than in argparse because both
    # flags also have image-mode consumers: --sana_latent_sample is read before the
    # is_video branch in _encode_latents, and --sana_flow_shift is applied unconditionally
    # in model/sana_training_model.py::load_sana_model. --sana_video_latent_norm needs no
    # gate: its only consumer is inside the is_video branch, so it flipped outright.
    # Runs may still pin any of these explicitly (CLI or JSON config) to override.
    if getattr(args, 'is_video', False):
        if args.sana_latent_sample is None:
            args.sana_latent_sample = "mode"
        if args.sana_flow_shift is None:
            args.sana_flow_shift = 3.0
    elif args.sana_latent_sample is None:
        args.sana_latent_sample = "sample"

    # Map the shared --resume_ckpt to SANA's resume_from when the user passes
    # it via a JSON config (resume_ckpt is what EveryDreamOptimizer.load() uses)
    if args.resume_from is None:
        args.resume_from = args.resume_ckpt

    if args.resume_from == 'findlast':
        args.resume_from = find_last_checkpoint(args.logdir, resolve_to_transformer=True)

    # Mirror AFTER resolving findlast: EveryDreamOptimizer.load() reads resume_ckpt,
    # and an unresolved 'findlast' made it look for optimizer_unet.pt in the CWD.
    if args.resume_ckpt is None or args.resume_ckpt == 'findlast':
        args.resume_ckpt = args.resume_from

    if args.lora_resume == 'findlast':
        args.lora_resume = find_last_lora(args.logdir)

    # Map sample_steps → used by SampleGenerator as default_sample_steps
    # (shared arg is sample_steps; train_sana historically called it sample_every)
    if not hasattr(args, 'sample_every'):
        args.sample_every = args.sample_steps

    # Ensure single resolution for video mode
    if args.is_video:
        if len(args.resolution) > 1:
            raise ValueError("Video training requires a single --resolution value")
        if args.resolution_multiplier and len(args.resolution_multiplier) > 1:
            raise ValueError("Video training requires a single resolution_multiplier value")

    # Parse the harness timestep override into an index list once, at setup, so
    # the hot draw path only consumes it (see _draw_stratified_timesteps).
    if getattr(args, "sana_fixed_timesteps", None) is not None:
        try:
            parsed = [int(tok) for tok in args.sana_fixed_timesteps.split(",") if tok.strip() != ""]
        except ValueError as exc:
            raise ValueError(f"--sana_fixed_timesteps must be comma-separated ints, got {args.sana_fixed_timesteps!r}") from exc
        if not parsed:
            raise ValueError("--sana_fixed_timesteps is set but contains no indices")
        if min(parsed) < 0:
            raise ValueError("--sana_fixed_timesteps indices must be >= 0")
        args.sana_fixed_timesteps = parsed

    # Derive gradient-accumulation multiplier expected by choose_effective_batch_size()
    batch_size = args.batch_size
    optimizer_batch_size = args.optimizer_batch_size
    if args.initial_batch_size is None:
        initial_bs = optimizer_batch_size if optimizer_batch_size is not None else batch_size
        args.initial_batch_size = initial_bs
    if args.final_batch_size is None:
        final_bs = optimizer_batch_size if optimizer_batch_size is not None else batch_size
        args.final_batch_size = final_bs

    # Resolution list validation (shared setup_args does this for SD/SDXL)
    if not isinstance(args.resolution, list):
        args.resolution = [args.resolution]
    if args.resolution_multiplier and len(args.resolution_multiplier) != len(args.resolution):
        raise ValueError(
            f"--resolution_multiplier: pass one multiplier per --resolution entry "
            f"(got {len(args.resolution_multiplier)} for {len(args.resolution)} resolutions)"
        )

    # Expand per-resolution slice-size lists
    args.forward_slice_size = _expand_to_per_resolution(
        args.forward_slice_size, args.resolution, "forward_slice_size"
    )
    args.max_backward_slice_size = _expand_to_per_resolution(
        args.max_backward_slice_size, args.resolution, "max_backward_slice_size"
    )

    if args.caption_cross_concatenation_p > 0:
        raise ValueError("--caption_cross_concatenation_p > 0 is not supported for SANA training")

    if getattr(args, 'dpo_p', 0) > 0:
        if not getattr(args, 'ema_device', None) or args.ema_device == 'cpu':
            logging.info("DPO enabled: force-enabling EMA as reference model")
            args.ema_device = "cuda"
        if not getattr(args, 'ema_decay_rate', None):
            args.ema_decay_rate = 0.9999

    # Validate --dpo_reference
    dpo_ref = getattr(args, 'dpo_reference', None)
    if dpo_ref is not None and dpo_ref != 'frozen' and not os.path.isfile(dpo_ref):
        raise ValueError(
            f"--dpo_reference must be 'frozen' or a path to an existing transformer safetensors file "
            f"(got: {dpo_ref!r})"
        )

    return args


def _expand_to_per_resolution(values: list, resolutions: list, name: str) -> list:
    """Broadcast a 1-element list to one entry per resolution, or validate length."""
    if not values:
        return values
    if len(values) == 1:
        return values * len(resolutions)
    if len(values) != len(resolutions):
        raise ValueError(
            f"--{name}: pass either one value (applied to all resolutions) or "
            f"one per resolution. Got {len(values)} values for {len(resolutions)} resolutions."
        )
    return values


def _init_sana_ema(model: SanaTrainingModel, args: Namespace, device: torch.device, log_folder: str) -> None:
    """Initialise (or resume) main EMA shadow weights for the SANA transformer.

    Supports three ``ema_device`` modes:
      * ``"disk"``  — EMA kept as ``transformer_ema.safetensors`` in an
                       ``ema_working/`` subdirectory.  Sets ``model.ema_working_dir``.
      * ``"cpu"`` / ``"cuda"`` — in-memory ``copy.deepcopy(model.transformer)``.
      * ``None`` (disabled) — no-op (handled by caller).

    When resuming (``args.resume_from`` directory contains a
    ``transformer_ema.safetensors`` sidecar), that sidecar is loaded
    automatically so accumulated EMA momentum is preserved.
    """
    import shutil

    if args.lora:
        # Adapter-params-only EMA, always in memory.  The sidecar lives inside
        # the adapter dir itself, so resume_dir is the lora_resume dir.
        init_lora_ema(model, args, device, args.lora_resume or "")
        return

    resume_dir = os.path.dirname(args.resume_from) if args.resume_from else ""

    # ── Disk-offload mode ──────────────────────────────────────────────────
    if args.ema_device == "disk":
        ema_wd = os.path.join(log_folder, "ema_working")
        os.makedirs(ema_wd, exist_ok=True)
        model.ema_working_dir = ema_wd

        working_file = os.path.join(ema_wd, "transformer_ema.safetensors")
        resume_file = os.path.join(resume_dir, "transformer_ema.safetensors")
        if not os.path.isfile(working_file):
            if os.path.isfile(resume_file):
                logging.info(f"EMA (disk): resuming transformer EMA from sidecar {resume_file}")
                shutil.copy2(resume_file, working_file)
            else:
                logging.info(f"EMA (disk): initialising transformer EMA from current weights → {working_file}")
                state = {k: v.detach().cpu().contiguous()
                         for k, v in model.transformer.state_dict().items()}
                safetensors.torch.save_file(state, working_file)
        else:
            logging.info(f"EMA (disk): found existing working file {working_file}")

        logging.info(
            f"EMA enabled (disk-offload): decay={args.ema_decay_rate}, "
            f"interval={args.ema_update_interval}, working_dir={ema_wd}"
        )
        return

    # ── In-memory mode (cpu / cuda) ───────────────────────────────────────
    if model.transformer_ema is None:
        ema = copy.deepcopy(model.transformer).to(args.ema_device, dtype=model.transformer.dtype)
        ema.requires_grad_(False)
        model.transformer_ema = ema
    else:
        model.transformer_ema = model.transformer_ema.to(args.ema_device, dtype=model.transformer.dtype)
        model.transformer_ema.requires_grad_(False)

    # Load sidecar if resuming
    if resume_dir:
        resume_file = os.path.join(resume_dir, "transformer_ema.safetensors")
        if os.path.isfile(resume_file):
            logging.info(f"EMA: loading transformer EMA sidecar from {resume_file}")
            sd = safetensors.torch.load_file(resume_file, device=args.ema_device)
            missing, unexpected = model.transformer_ema.load_state_dict(sd, strict=False)
            if missing:
                logging.warning(f"EMA resume: transformer missing keys (first 5): {missing[:5]}")
            if unexpected:
                logging.warning(f"EMA resume: transformer unexpected keys (first 5): {unexpected[:5]}")
        else:
            logging.info(
                f"EMA: no sidecar for transformer at {resume_file!r} — "
                f"initialising from current weights"
            )

    logging.info(
        f"EMA enabled (in-memory, device={args.ema_device}): "
        f"decay={args.ema_decay_rate}, interval={args.ema_update_interval}"
    )


def parse_sana_args() -> Namespace:
    """
    Parses CLI / JSON config args for SANA training.

    Uses the shared EveryDream2 arg parser so that all optimizer, data, logging,
    and timestep-sampling flags are identical between train.py and train_sana.py,
    making JSON config files interchangeable between the two entry points.

    SANA-specific flags (--model_id, --resume_from, --save_every,
    --max_sequence_length) are added on top via _add_sana_args().
    """
    args = parse_train_args(
        description="Train SANA model with EveryDream2 infrastructure",
        extra_args_fn=_add_sana_args,
        require_resume_ckpt=False,
    )
    return _setup_sana_args(args)



# ---------------------------------------------------------------------------
# Training-variables setup
# ---------------------------------------------------------------------------

def setup_sana_training_variables(args: Namespace) -> TrainingVariables:
    """
    Creates and initialises a TrainingVariables instance from the unified args
    namespace. Correctly builds per-resolution forward/backward slice-size maps.
    """
    tv = TrainingVariables()
    tv.setup_default_slice_sizes(args)
    return tv


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------


def _encoder_short_name(text_encoder: torch.nn.Module) -> str:
    """Short, filesystem-safe identifier for the text encoder model."""
    name = getattr(text_encoder, 'name_or_path', '')
    name = name or getattr(text_encoder.config, 'name_or_path', '') if hasattr(text_encoder, 'config') else name
    name = name or 'text_encoder'
    # sanitise for use in filenames
    return re.sub(r'[^a-zA-Z0-9_-]', '_', os.path.basename(name))


def _resolve_sana_source_items(args: Namespace) -> list:
    """Resolve ImageSourceItems for all configured SANA resolutions (vae_resize_factor=32)."""
    aspects_per_resolution = {
        r: aspects_module.get_aspect_buckets(r)
        for r in args.resolution
    }
    return resolve_image_source_items(args, aspects_per_resolution, vae_resize_factor=32)


def _build_sana_validator(
    args: Namespace,
    image_source_items: list,
    model: SanaTrainingModel,
    log_writer: SummaryWriter,
) -> tuple[EveryDreamValidator | None, list]:
    """Create EveryDreamValidator if --validation_config is set, returning (validator, remaining_items)."""
    if args.validation_config is None or args.validation_config == "None":
        return None, image_source_items

    default_val_bs = args.forward_slice_size[0] if args.forward_slice_size else args.batch_size
    validator = EveryDreamValidator(
        args.validation_config,
        default_batch_size=default_val_bs,
        resolution=args.resolution[0],
        log_writer=log_writer,
        approx_epoch_length=sum(i.multiplier for i in image_source_items) / args.batch_size,
        vae_resize_factor=32,
        default_motion_score=args.default_motion_score if args.is_video else 30,
    )
    remaining_items = validator.prepare_validation_splits(image_source_items, model=model)
    return validator, remaining_items


def _make_sana_validation_callbacks(
    model: SanaTrainingModel,
    args: Namespace,
    device: torch.device,
    sample_generator: SampleGenerator,
):
    """Build (get_conditioning, get_prediction_and_target, make_inference_pipe) for EveryDreamValidator."""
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
            model.load_textenc_to_device('cpu')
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
            model.load_vae_to_device('cpu')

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

    return get_conditioning, get_prediction_and_target, make_inference_pipe


def _run_sana_validation(
    validator: EveryDreamValidator,
    model: SanaTrainingModel,
    global_step: int,
    args: Namespace,
    device: torch.device,
    sample_generator: SampleGenerator,
    context_label: str,
) -> None:
    """Execute one SANA validation pass, logging and continuing on exception (mirrors train.py)."""
    get_conditioning, get_prediction_and_target, make_inference_pipe = _make_sana_validation_callbacks(
        model=model,
        args=args,
        device=device,
        sample_generator=sample_generator,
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


def build_sana_data_loader(
    args: Namespace,
    seed: int,
    plugin_runner: PluginRunner,
    image_source_items: list | None = None,
):
    """
    Resolves ImageSourceItems for every resolution in args.resolution, merges
    them, and returns a (EveryDreamBatch, torch DataLoader) pair.

    Images are returned in [-1, 1] range — the correct input range for
    diffusers AutoencoderDC.
    """
    from data.data_loader import DataLoaderMultiAspect
    from data.every_dream import EveryDreamBatch, build_torch_dataloader

    global_resolution_weights = {
        r: (args.resolution_multiplier[i] if args.resolution_multiplier else 1.0)
        for i, r in enumerate(args.resolution)
    }
    if any(w != 1.0 for w in global_resolution_weights.values()):
        logging.info(f"SANA data: resolution weights: {global_resolution_weights}")

    if image_source_items is None:
        image_source_items = _resolve_sana_source_items(args)

    data_loader_multi_aspect = DataLoaderMultiAspect(
        image_train_items=image_source_items,
        seed=seed,
        batch_size=args.batch_size,
        caption_variants=args.caption_variants,
        expand_caption_variants=args.expand_caption_variants,
        global_resolution_weights=global_resolution_weights,
    )

    dataset = EveryDreamBatch(
        data_loader=data_loader_multi_aspect,
        tokenizer=None,
        seed=seed,
        plugin_runner=plugin_runner,
        default_motion_score=args.default_motion_score if args.is_video else 30,
        load_dpo_bad=getattr(args, 'load_dpo_bad', False),
        rotation_degrees=getattr(args, 'rotation_degrees', 0.0),
    )

    data_loader = build_torch_dataloader(
        dataset,
        batch_size=args.batch_size,
        num_workers=args.num_dataloader_workers if args.num_dataloader_workers is not None else 4,
    )

    if args.is_video:
        from data.video_train_item import set_debug_video_path
        set_debug_video_path(os.path.join(args.logdir, 'debug_video_frames'))

    return dataset, data_loader


# ---------------------------------------------------------------------------
# VAE encoding helper
# ---------------------------------------------------------------------------

def _wan_normalize_latents(latents: torch.Tensor, vae_config) -> torch.Tensor:
    """Per-channel Wan latent normalization: (z - latents_mean) / latents_std.

    Same formula the official WanVAE wrapper applies to the posterior mode
    (scale=[mean, 1/std]; upstream diffusion/model/wan/vae.py @890e5000, vendored
    in debug/sana_ref/vae_wan_encode.py) and the inverse of the decode
    un-normalization in diffusers' SanaVideoPipeline. Latents stay fp32 through
    the math — the official normalizes inside the fp32 wrapper.
    """
    z_dim = vae_config.z_dim
    mean = torch.tensor(list(vae_config.latents_mean), dtype=torch.float32).view(1, z_dim, 1, 1, 1)
    std = torch.tensor(list(vae_config.latents_std), dtype=torch.float32).view(1, z_dim, 1, 1, 1)
    mean = mean.to(latents.device, latents.dtype)
    std = std.to(latents.device, latents.dtype)
    return (latents - mean) / std


def _encode_latents(
    model: SanaTrainingModel,
    images: torch.Tensor,
    device: torch.device,
    slice_size: int=None,
    video_latent_norm: str = "none",
    latent_sample: str = "sample",
) -> torch.Tensor:
    """
    Encodes a batch of images via the model's VAE.
    Image mode: returns latents * vae.config.scaling_factor (unchanged).
    Video mode (AutoencoderKLWan has no scaling_factor):
      --sana_video_latent_norm wan (default, official) -> per-channel
        latents_mean/latents_std normalization;
      'none' -> latents as-is (no-op 1.0 scale, the pre-fix broken-as-shipped
        distribution, kept selectable for bd g12.1/g12.4 repro).
    --sana_latent_sample mode (video default) uses the deterministic posterior mean
    (official WanVAE.encode returns mu); 'sample' is the image-mode default and the
    pre-fix video behavior.
    NOTE: the keyword defaults below are the PRE-FIX shipped values on purpose — they
    only apply if a caller omits them. Real call sites pass the resolved args.* values
    (see _setup_sana_args, which applies the s78 video/image gate).
    AutoencoderDC output has ``.latent``; AutoencoderKL output has ``.sample``.
    Casts images to the VAE's dtype, not the transformer's.
    """
    if slice_size is not None:
        results = []
        for slice_start in range(0, images.shape[0], slice_size):
            results.append(_encode_latents(model, images[slice_start:slice_start + slice_size], device,
                                           video_latent_norm=video_latent_norm,
                                           latent_sample=latent_sample))
        return torch.cat(results, dim=0)

    """ original: 
    # Video data processing (original code)
                        z = vae_encode(
                            config.vae.vae_type,
                            vae,
                            batch[0].permute(0, 2, 1, 3, 4).to(vae_dtype),
                            device=accelerator.device,
                            cache_key=data_info["cache_key"],
                            if_cache=config.vae.if_cache,
                            data_info=data_info,
                        )  # B,F,C,H,W -> B,C,F,H,W
    """

    vae_dtype = next(model.vae.parameters()).dtype
    with torch.no_grad():
        encoded = model.vae.encode(images.to(device, dtype=vae_dtype))
        if hasattr(encoded, "latent"):
            latents = encoded.latent
        elif latent_sample == "mode":
            latents = encoded.latent_dist.mode()
        else:
            latents = encoded.latent_dist.sample()
    stage_dump.dump_stage(latents, Stage.VAE_ENCODE_RAW, extra={"is_video": bool(model.is_video)})
    if model.is_video:
        if video_latent_norm == "wan":
            latents = _wan_normalize_latents(latents, model.vae.config)
        out = latents.to(model.dtype)
        stage_dump.dump_stage(out, Stage.LATENTS_SCALED, extra={"video_latent_norm": video_latent_norm,
                                                                "latent_sample": latent_sample})
        return out
    out = latents.to(model.dtype) * model.vae.config.scaling_factor
    stage_dump.dump_stage(out, Stage.LATENTS_SCALED)
    return out


@torch.no_grad()
def _record_param_drift(model, global_step: int, log_writer, logdir) -> dict:
    """Aggregate stats of the TRAINABLE transformer tensors -> tensorboard +
    param_drift.csv in the logdir (bd g12.1; opt-in via --param_drift_every).
    Cleanly detects slow bf16 master-weight blowup: norms grow monotonically
    while loss may still look normal. Returns the row dict (for tests)."""
    trainable = [p for p in model.transformer.parameters() if p.requires_grad]
    if not trainable:
        return {}
    sum_sq, sum_abs, mx, nelems, bad = 0.0, 0.0, 0.0, 0, 0
    for p in trainable:
        d = p.detach().double()
        sum_sq += float(d.pow(2).sum())
        sum_abs += float(d.abs().sum())
        mx = max(mx, float(d.abs().max()))
        nelems += d.numel()
        bad += int((~torch.isfinite(d)).sum())
    row = {
        "step": global_step,
        "l2": sum_sq ** 0.5,
        "mean_abs": sum_abs / nelems,
        "max_abs": mx,
        "nonfinite": bad,
        "trainable_elems": nelems,
    }
    if log_writer is not None:
        log_writer.add_scalar("param_drift/l2", row["l2"], global_step=global_step)
        log_writer.add_scalar("param_drift/mean_abs", row["mean_abs"], global_step=global_step)
        log_writer.add_scalar("param_drift/max_abs", row["max_abs"], global_step=global_step)
        log_writer.add_scalar("param_drift/nonfinite", row["nonfinite"], global_step=global_step)
    csv_path = os.path.join(logdir, "param_drift.csv")
    new_file = not os.path.exists(csv_path)
    with open(csv_path, "a", encoding="utf-8") as f:
        if new_file:
            f.write(",".join(row.keys()) + "\n")
        f.write(",".join(f"{v:.10g}" if isinstance(v, float) else str(v) for v in row.values()) + "\n")
    return row


def _maybe_dump_sigma_schedule(args: Namespace, noise_scheduler) -> None:
    """With --sana_dump_dir set, persist + log the effective (post-shift)
    training sigma/timestep schedule — the schedule stage of the 1:1 comparison
    harness (doc/SANA_VIDEO_DEBUG.md §1). No-op when the flag is unset."""
    dump_dir = getattr(args, "sana_dump_dir", None)
    if not dump_dir:
        return
    os.makedirs(dump_dir, exist_ok=True)
    sigmas = noise_scheduler.sigmas.float()
    timesteps = noise_scheduler.timesteps.float()
    out_path = os.path.join(dump_dir, "sigma_schedule.npz")
    np.savez(out_path, sigmas=sigmas.numpy(), timesteps=timesteps.numpy(),
             shift=float(noise_scheduler.shift))
    qs = torch.quantile(sigmas, torch.tensor([0.0, 0.25, 0.5, 0.75, 1.0]))
    logging.info(
        f" * [sana dump] sigma schedule (shift={noise_scheduler.shift:.4f}): "
        f"min={qs[0]:.4f} q25={qs[1]:.4f} med={qs[2]:.4f} q75={qs[3]:.4f} max={qs[4]:.4f} -> {out_path}"
    )


# ---------------------------------------------------------------------------
# Per-batch resolution bookkeeping
# ---------------------------------------------------------------------------

def _update_tv_for_batch(tv: TrainingVariables, full_batch: dict, args: Namespace) -> None:
    """
    Sets tv.batch_resolution, tv.forward_slice_size, and tv.max_backward_slice_size
    from the actual pixel count of the current batch.  Must be called once per batch
    before train_sana_step().

    For video tensors (B, C, F, H, W), the spatial dims are at index -2, -1.
    """
    if full_batch["image"].ndim == 5:
        image_pixel_count = full_batch["image"].shape[-2] * full_batch["image"].shape[-1]
    else:
        image_pixel_count = full_batch["image"].shape[2] * full_batch["image"].shape[3]
    tv.batch_resolution = get_best_match_resolution(args.resolution, image_pixel_count)
    tv.forward_slice_size = tv.default_forward_slice_size[tv.batch_resolution]
    tv.max_backward_slice_size = tv.default_max_backward_slice_size[tv.batch_resolution]


# ---------------------------------------------------------------------------
# Per-step training
# ---------------------------------------------------------------------------

def train_sana_step(
    full_batch: dict,
    model: SanaTrainingModel,
    tv: TrainingVariables,
    ed_optimizer: EveryDreamOptimizer,
    log_data: LogData,
    steps_pbar,
    device: torch.device,
    args: Namespace,
    train_progress_01,
    plugin_runner=None,
    log_writer: SummaryWriter = None,
) -> None:
    """
    Handles per-batch SANA training: text encoding, VAE encoding, timestep sampling,
    then delegates nibbling/accumulation/backward/step to run_accumulation_loop().
    """
    stage_dump.set_current_step(tv.global_step)

    # 1. Text-encode the full batch once (encoder is frozen), with OOM retry
    caption_variants = select_caption_variants(
        full_batch["captions"],
        requested_variants=args.caption_variants
    )
    assert len(caption_variants) == 1
    caption_variant = caption_variants[0]
    del caption_variants

    if args.debug_save_memory_snapshots:
        _dump_memory_snapshot(
            os.path.join(getattr(args, '_snapshot_dir', '.'), f"gs{tv.global_step:06d}.pickle")
        )

    encoder_id = _encoder_short_name(model.text_encoder)

    # Pre-encode null conditioning once for this step
    model.load_textenc_to_device(device)
    null_y, null_y_mask = encode_null_prompt(
        model.tokenizer,
        model.text_encoder,
        device,
        max_sequence_length=model.max_sequence_length,
        complex_human_instruction=model.complex_human_instruction or None,
        dtype=model.dtype,
        cache_path=None,
    )
    if args.offload_text_encoder:
        model.load_textenc_to_device('cpu')

    # Whole-batch VAE encode + noise, so a full-batch Hungarian match is possible.
    # Attached to full_batch so _subdivide_batch_part slices them per nibble for free.
    model.load_vae_to_device(device)
    clean_latents = repeat_with_oom_handling(
        initial_slice_size=tv.forward_slice_size,
        callback=lambda sz: _encode_latents(model, full_batch["image"], device, slice_size=sz,
                                            video_latent_norm=args.sana_video_latent_norm,
                                            latent_sample=args.sana_latent_sample),
        oom_log_info=f"OOM gs:{tv.global_step} SANA VAE encode full batch",
    )
    if args.offload_vae:
        model.load_vae_to_device('cpu')

    harness_noise_seed = getattr(args, "sana_harness_noise_seed", None)
    if harness_noise_seed is not None:
        # Harness parity (bead 2up.3): deterministic draw independent of the
        # global RNG stream so the official-side runner can reproduce it.
        _gen = torch.Generator(device=clean_latents.device).manual_seed(int(harness_noise_seed))
        noise_full = torch.randn(clean_latents.shape, generator=_gen,
                                 dtype=clean_latents.dtype, device=clean_latents.device)
    else:
        noise_full = torch.randn_like(clean_latents)
    if args.noise_hungarian_match:
        perm = do_hungarian_noise_permutation(
            clean_latents, noise_full, args.noise_hungarian_pool_size
        )
        raw_error, opt_error = matched_noise_errors(clean_latents, noise_full, perm)
        log_data.extra_data['hungarian_error_sum_raw'] += raw_error
        log_data.extra_data['hungarian_error_sum_opt'] += opt_error
        noise_full = noise_full[perm]

    stage_dump.dump_stage(noise_full, Stage.NOISE,
                          extra={"hungarian_matched": bool(args.noise_hungarian_match),
                                 "harness_seed": harness_noise_seed})

    full_batch["clean_latents"] = clean_latents
    full_batch["noise"] = noise_full

    def _save_embedding_to_cache(
        pathname: str, variant: str, embeds: torch.Tensor, mask: torch.Tensor,
        caption_text: str,
    ):
        """Write a single cache entry to disk (no-op if already exists)."""
        import safetensors.torch as _st
        sha = hashlib.sha256(caption_text.encode("utf-8")).hexdigest()[:8]
        stem, _ = os.path.splitext(pathname)
        cache_path = f"{stem}.{encoder_id}.{variant}.{sha}.embeddings.safetensors"
        if not os.path.exists(cache_path):
            _st.save_file(
                {"embeds": embeds.contiguous(), "mask": mask.contiguous()},
                cache_path,
            )

    def _pad_to_max_n(embeds: list, masks: list):
        """Pad all entries in-place to the same N (second axis)."""
        max_n = max(e.shape[1] for e in embeds)
        for i in range(len(embeds)):
            n = embeds[i].shape[1]
            if n < max_n:
                embeds[i] = torch.nn.functional.pad(embeds[i], (0, 0, 0, max_n - n), value=0.0)
                masks[i] = torch.nn.functional.pad(masks[i], (0, max_n - n), value=False)

    def nibble_loss_fn(nibble: dict) -> torch.Tensor:
        n = nibble["image"].shape[0]

        # — try reading from the JIT embedding cache first —
        precomputed_variant = nibble.get("precomputed_embeddings", {}).get(caption_variant, [])
        all_cached = bool(precomputed_variant) and all(p is not None for p in precomputed_variant)

        if all_cached:
            embeds_list = [p["embeds"].to(device) for p in precomputed_variant]
            mask_list = [p["mask"].to(device) for p in precomputed_variant]
            for i in range(len(embeds_list)):
                embeds_list[i], mask_list[i] = _trim_to_actual_length(embeds_list[i], mask_list[i])
            _pad_to_max_n(embeds_list, mask_list)
            y = torch.cat(embeds_list, dim=0).to(device, dtype=model.dtype)
            y_mask = torch.cat(mask_list, dim=0).to(device)
        else:
            ti_active = plugin_runner is not None and any(
                type(p).__name__ == 'TextualInversionPlugin' for p in plugin_runner.plugins
            )
            ti_grad_ctx = torch.enable_grad() if ti_active else contextlib.nullcontext()
            with torch.no_grad(), pause_memory_history(), ti_grad_ctx:
                model.load_textenc_to_device(device)

                if precomputed_variant and any(p is not None for p in precomputed_variant):
                    # — partially cached: encode only the missing ones —
                    need_encode: list[tuple[int, str]] = [
                        (i, c) for i, (c, p) in
                        enumerate(zip(nibble["captions"][caption_variant], precomputed_variant))
                        if p is None
                    ]
                    missing_captions = [c for _, c in need_encode]
                    new_embeds, new_mask = repeat_with_oom_handling(
                        initial_slice_size=tv.forward_slice_size,
                        callback=lambda sz: encode_prompts(
                            model.tokenizer, model.text_encoder, missing_captions, device,
                            max_sequence_length=model.max_sequence_length,
                            complex_human_instruction=model.complex_human_instruction or None,
                            dtype=model.dtype,
                            slice_size=sz,
                        ),
                        oom_log_info=f"OOM gs:{tv.global_step}/l:{tv.accumulated_loss_images_count} SANA text encoder encode",
                    )
                    # — write newly encoded entries to disk —
                    if args.cache_text_embeddings:
                        for j, (orig_idx, _) in enumerate(need_encode):
                            _save_embedding_to_cache(
                                pathname=nibble["pathnames"][orig_idx],
                                variant=caption_variant,
                                embeds=new_embeds[j:j+1],
                                mask=new_mask[j:j+1],
                                caption_text=nibble["captions"][caption_variant][orig_idx],
                            )

                    # — merge cached + newly computed —
                    embeds_list = [None] * len(nibble["pathnames"])
                    mask_list   = [None] * len(nibble["pathnames"])
                    for i, p in enumerate(precomputed_variant):
                        if p is not None:
                            embeds, mask = p["embeds"].to(device), p["mask"].to(device)
                            embeds, mask = _trim_to_actual_length(embeds, mask)
                            embeds_list[i] = embeds
                            mask_list[i]   = mask
                    for j, (orig_idx, _) in enumerate(need_encode):
                        embeds_list[orig_idx] = new_embeds[j:j+1].to(device)
                        mask_list[orig_idx]   = new_mask[j:j+1].to(device)

                    _pad_to_max_n(embeds_list, mask_list)
                    y = torch.cat(embeds_list, dim=0).to(device, dtype=model.dtype)
                    y_mask = torch.cat(mask_list, dim=0).to(device)
                else:
                    # — nothing cached: encode everything —
                    y, y_mask = repeat_with_oom_handling(
                        initial_slice_size=tv.forward_slice_size,
                        callback=lambda sz: encode_prompts(
                            model.tokenizer, model.text_encoder,
                            nibble["captions"][caption_variant], device,
                            max_sequence_length=model.max_sequence_length,
                            complex_human_instruction=model.complex_human_instruction or None,
                            dtype=model.dtype,
                            slice_size=sz,
                        ),
                        oom_log_info=f"OOM gs:{tv.global_step}/l:{tv.accumulated_loss_images_count} SANA text encoder encode",
                    )
                    # — write all newly encoded entries to disk —
                    if args.cache_text_embeddings:
                        for i in range(y.shape[0]):
                            _save_embedding_to_cache(
                                pathname=nibble["pathnames"][i],
                                variant=caption_variant,
                                embeds=y[i:i+1],
                                mask=y_mask[i:i+1],
                                caption_text=nibble["captions"][caption_variant][i],
                            )

                if args.offload_text_encoder:
                    model.load_textenc_to_device('cpu')

        # Build conditional dropout mask
        n = y.shape[0]
        cd_mask = torch.zeros(n, dtype=torch.bool, device=y.device)
        for i in range(n):
            p = nibble.get("cond_dropout", [None] * n)[i]
            if p is None:
                p = args.cond_dropout
            cd_mask[i] = random.random() < p

        if cd_mask.any():
            n_dropped = cd_mask.sum().item()
            _null_y = null_y
            _null_y_mask = null_y_mask
            if _null_y.shape[1] < y.shape[1]:
                _null_y = F.pad(_null_y, (0, 0, 0, y.shape[1] - _null_y.shape[1]), value=0.0)
                _null_y_mask = F.pad(_null_y_mask, (0, y.shape[1] - _null_y_mask.shape[1]), value=False)
            y[cd_mask] = _null_y.expand(n_dropped, -1, -1)
            y_mask[cd_mask] = _null_y_mask.expand(n_dropped, -1)

        stage_dump.dump_stage(y, Stage.PROMPT_EMBEDS,
                              extra={"captions": [str(c) for c in nibble["captions"][caption_variant]]})
        stage_dump.dump_stage(y_mask, Stage.PROMPT_EMBEDS, sub="mask")

        if args.debug_save_memory_snapshots:
            _dump_memory_snapshot(
                os.path.join(getattr(args, '_snapshot_dir', '.'), f"gs{tv.global_step:06d}.pickle")
            )

        # 2. Clean latents + noise were precomputed at full-batch scope; the nibble
        #    machinery already sliced them along dim 0.
        clean_latents = nibble["clean_latents"]

        if args.debug_save_memory_snapshots:
            _dump_memory_snapshot(
                os.path.join(getattr(args, '_snapshot_dir', '.'), f"gs{tv.global_step:06d}.pickle")
            )

        # 3. Sample stratified flow-matching timesteps for the full batch
        timesteps = _draw_stratified_timesteps(n, tv, model, args, device)
        stage_dump.dump_stage(timesteps, Stage.TIMESTEPS_SIGMA, sub="t")
        stage_dump.dump_stage(
            model.noise_scheduler.get_sigmas_for_timesteps(timesteps.cpu()), Stage.TIMESTEPS_SIGMA, sub="sigma")

        # Noise was precomputed once (and optionally Hungarian-matched) at full-batch scope
        noise = nibble["noise"]

        loss_full, model_pred, target = repeat_with_oom_handling(
            initial_slice_size=tv.forward_slice_size,
            callback=lambda slice_size: compute_sana_loss(
                model.transformer,
                model.noise_scheduler,
                clean_latents,
                y,
                y_mask,
                timesteps,
                noise=noise,
                slice_size=slice_size
            ),
            oom_log_info=f"OOM gs:{tv.global_step}/l:{tv.accumulated_loss_images_count} SANA transformer forward",
        )
        mean_dims = list(range(1, len(target.shape)))
        loss_1d = loss_full.mean(dim=mean_dims)

        # Hinge + loss scale (matches SD/SDXL path in core/step.py)
        loss_scale = nibble.get("loss_scale", torch.ones(n, device=device))
        if loss_scale.ndim == 0:
            loss_scale = loss_scale.expand(n)
        loss_1d = apply_negative_loss_hinge(
            loss_1d, (loss_scale < 0).to(loss_1d.device), margin=args.negative_loss_margin
        )
        loss_1d = loss_1d * loss_scale.abs().to(loss_1d.device)

        # Teacher distillation (frozen snapshot, full-latent MSE)
        if (model.teacher_transformer is not None
                and args.teacher_lambda > 0
                and random.random() < args.teacher_p):

            # Optional timestep cap
            do_teacher = torch.ones(n, dtype=torch.bool, device=device)
            if args.teacher_timestep_max is not None:
                do_teacher &= (timesteps < args.teacher_timestep_max)

            if do_teacher.any():
                with torch.no_grad():
                    _, teacher_pred, _ = compute_sana_loss(
                        model.teacher_transformer, model.noise_scheduler,
                        clean_latents, y, y_mask, timesteps,
                        noise=noise,
                        slice_size=tv.forward_slice_size,
                    )

                l_teacher = F.mse_loss(
                    model_pred.float(), teacher_pred.float(), reduction='none'
                ).mean(dim=list(range(1, model_pred.ndim)))

                # Per-sample lambda with optional SNR falloff
                teacher_lambda_val = get_teacher_lambda(
                    timesteps, args, noise_scheduler=model.noise_scheduler
                )
                l_teacher[~do_teacher] = 0
                loss_1d = loss_1d + args.teacher_lambda * teacher_lambda_val * l_teacher

                if log_writer is not None:
                    log_writer.add_scalar("loss/teacher", l_teacher.mean().item(), global_step=tv.global_step)
                    log_writer.add_scalar("loss/teacher_lambda", teacher_lambda_val.mean().item(), global_step=tv.global_step)

        # loss_preview_image — concatenate model_pred, target, loss along spatial dim
        log_data.loss_preview_image = torch.cat(
            [model_pred, target, loss_full],
            dim=-2
        ).detach().clone().cpu()
        del loss_full

        # Diffusion-DPO RLHF loss
        has_dpo = nibble.get('dpo_bad') is not None
        _ref = getattr(model, 'dpo_reference_transformer', None)
        if _ref is None:
            _ref = model.transformer_ema
        if has_dpo and _ref is None:
            logging.warning("DPO requested but no reference model available; skipping DPO this step")
            has_dpo = False
        if has_dpo:
            dpo_bad_images = nibble["dpo_bad"]
            dpo_mask = dpo_bad_images.sum(dim=[1, 2, 3]) != 0

            if dpo_mask.any():
                if args.offload_vae:
                    model.load_vae_to_device(device)
                z_bad = repeat_with_oom_handling(
                    initial_slice_size=tv.forward_slice_size,
                    callback=lambda sz: _encode_latents(
                        model, dpo_bad_images[dpo_mask], device, slice_size=sz,
                        video_latent_norm=args.sana_video_latent_norm,
                        latent_sample=args.sana_latent_sample),
                    oom_log_info=f"OOM gs:{tv.global_step} DPO VAE encode bad",
                )
                if args.offload_vae:
                    model.load_vae_to_device('cpu')

                dpo_loss_1d, dpo_info = compute_sana_dpo_loss(
                    policy_transformer=model.transformer,
                    reference_transformer=_ref,
                    noise_scheduler=model.noise_scheduler,
                    z_good=clean_latents[dpo_mask],
                    z_bad=z_bad,
                    y=y[dpo_mask],  # text embeddings
                    y_mask=y_mask[dpo_mask],  # text attention mask
                    timesteps=timesteps[dpo_mask],
                    noise=noise[dpo_mask],
                    beta=args.dpo_beta,
                    slice_size=tv.forward_slice_size,
                    model_pred_good=model_pred[dpo_mask],
                    target_good=target[dpo_mask],
                    signal_clip=getattr(args, 'dpo_signal_clip', 10.0),
                )

                # Replace the loss for DPO images
                loss_1d[dpo_mask] = dpo_loss_1d

                if log_writer is not None:
                    log_writer.add_scalar("loss/dpo", dpo_loss_1d.mean().item(),
                                          global_step=tv.global_step)
                    log_writer.add_scalar("loss/dpo_signal", dpo_info["dpo_signal"].mean().item(),
                                          global_step=tv.global_step)
        del model_pred, target

        # Self-Flow representation loss
        has_ema_teacher = model.transformer_ema is not None
        do_self_flow = (
            has_ema_teacher
            and random.random() < args.self_flow_p
        )
        if do_self_flow:
            num_train_timesteps = model.noise_scheduler.config.num_train_timesteps
            s_timesteps = torch.randint(0, num_train_timesteps, (n,), device=device)
            s_timesteps = TrainFlowMatchEulerDiscreteScheduler.get_shifted_timesteps(
                s_timesteps, model.noise_scheduler.timesteps
            )
            patch_size = getattr(model.transformer.config, 'patch_size', 1)

            x_tau, x_tau_min, tau_min_ts, tau_1d, tau_mask_1d = build_self_flow_latents(
                latents=clean_latents,
                noise=noise,
                noise_scheduler=model.noise_scheduler,
                t=timesteps,
                s=s_timesteps,
                mask_ratio=args.self_flow_mask_ratio,
                patch_size=patch_size,
            )

            # Resolve hook modules: student block in live model, teacher block in EMA
            sf_student_mod, sf_teacher_mod = get_self_flow_modules(
                model.transformer, model.transformer_ema, args.self_flow_mode
            )

            # Student forward (grad-enabled) — hook on block to capture intermediate features
            student_storage = {}
            def _sf_student_hook(module, inp, output):
                out = output[0] if isinstance(output, tuple) else output
                student_storage['h'] = out
            student_handle = sf_student_mod.register_forward_hook(_sf_student_hook)
            try:
                model.transformer(
                    hidden_states=x_tau.to(dtype=y.dtype),
                    encoder_hidden_states=y,
                    timestep=tau_1d.to(dtype=y.dtype),
                    encoder_attention_mask=y_mask,
                )
            finally:
                student_handle.remove()

            # Teacher forward (no grad) — teacher IS the main EMA
            # Must call the full model (not the block) so time_embed processes the timestep
            teacher_storage = {}
            def _sf_teacher_hook(module, inp, output):
                out = output[0] if isinstance(output, tuple) else output
                teacher_storage['h'] = out

            teacher_handle = sf_teacher_mod.register_forward_hook(_sf_teacher_hook)
            try:
                with torch.no_grad():
                    model.transformer_ema(
                        hidden_states=x_tau_min.to(dtype=y.dtype),
                        encoder_hidden_states=y,
                        timestep=tau_min_ts.to(dtype=y.dtype),
                        encoder_attention_mask=y_mask,
                    )
            finally:
                teacher_handle.remove()

            l_rep_1d = compute_self_flow_loss(
                student_features=student_storage['h'],
                teacher_features=teacher_storage['h'],
                proj_head=model.self_flow_proj_head,
                debug_mask=tau_mask_1d
            )
            if log_writer is not None and (tv.global_step + 1) % args.log_step == 0:
                log_writer.add_scalar("loss/self_flow", l_rep_1d.mean().item(), global_step=tv.global_step)
            loss_1d = loss_1d + args.self_flow_gamma * l_rep_1d

        # Log CD vs non-CD loss
        log_data.loss_log_step_cd.append(
            loss_1d[cd_mask].mean().detach().item() if cd_mask.any() else 0
        )
        log_data.loss_log_step_non_cd.append(
            loss_1d[~cd_mask].mean().detach().item() if (~cd_mask).any() else 0
        )

        # Per-timestep coverage (feeds histograms in do_log_step)
        for t in timesteps:
            log_data.timestep_coverage[int(t.item())] += 1
            log_data.cumulative_timestep_coverage[int(t.item())] += 1

        del y, y_mask, clean_latents

        return loss_1d

    if args.debug_save_memory_snapshots:
        _dump_memory_snapshot(
            os.path.join(getattr(args, '_snapshot_dir', '.'), f"gs{tv.global_step:06d}.pickle")
        )

    def did_step_optimizer_cb():
        _do_post_optimizer_ema_update(model, tv, args=args, device=device)

    # 5. Generic accumulation loop (handles nibbling, OOM, backward, optimizer.step)
    run_accumulation_loop(
        full_batch=full_batch,
        tv=tv,
        ed_optimizer=ed_optimizer,
        model=model,
        nibble_loss_fn=nibble_loss_fn,
        plugin_runner=plugin_runner,
        log_data=log_data,
        steps_pbar=steps_pbar,
        did_step_optimizer_cb=did_step_optimizer_cb,
        args=args,
        train_progress_01=train_progress_01,
        log_writer=log_writer,
    )


def _draw_stratified_timesteps(
    batch_size: int,
    tv: TrainingVariables,
    model: SanaTrainingModel,
    args: Namespace,
    device: torch.device,
) -> torch.Tensor:
    """
    Returns a (batch_size,) float tensor of flow-matching timestep values.

    Uses multirank stratified sampling when args.timesteps_multirank_stratified is
    True (mirrors the path in core/step.py).  Falls back to uniform random integer
    indices otherwise.

    The integer indices are converted to float timestep values via
    TrainFlowMatchEulerDiscreteScheduler.get_shifted_timesteps(), which incorporates
    any configured frequency shift.
    """
    fixed = getattr(args, "sana_fixed_timesteps", None)
    if fixed:
        # Harness parity mode (--sana_fixed_timesteps): deterministic cycling
        # through an explicit index list, replacing the random draws entirely.
        cursor = getattr(tv, "_fixed_timestep_cursor", 0)
        idxs = [fixed[(cursor + i) % len(fixed)] for i in range(batch_size)]
        tv._fixed_timestep_cursor = cursor + batch_size
        timestep_indices = torch.tensor(idxs, dtype=torch.long)
        return TrainFlowMatchEulerDiscreteScheduler.get_shifted_timesteps(
            timestep_indices, model.noise_scheduler.timesteps
        ).to(device)

    if args.timesteps_multirank_stratified:
        while (
            tv.remaining_stratified_timesteps is None
            or tv.remaining_stratified_timesteps.shape[0] < max(batch_size, tv.desired_effective_batch_size)
        ):
            chunk = get_multirank_stratified_random_timesteps(
                batch_size=tv.desired_effective_batch_size,
                device=device,
                distribution=args.timesteps_multirank_stratified_distribution,
                alpha=args.timesteps_multirank_stratified_alpha,
                beta=args.timesteps_multirank_stratified_beta,
                mode_scale=args.timesteps_multirank_stratified_mode_scale,
                stratify=args.timesteps_multirank_stratified_stratify,
            )
            tv.remaining_stratified_timesteps = (
                chunk if tv.remaining_stratified_timesteps is None
                else torch.cat([tv.remaining_stratified_timesteps, chunk])
            )
        timestep_indices = tv.remaining_stratified_timesteps[:batch_size]
        tv.remaining_stratified_timesteps = tv.remaining_stratified_timesteps[batch_size:]
    else:
        num_train_timesteps = model.noise_scheduler.config.num_train_timesteps
        timestep_indices = torch.randint(0, num_train_timesteps, (batch_size,))

    return TrainFlowMatchEulerDiscreteScheduler.get_shifted_timesteps(
        timestep_indices, model.noise_scheduler.timesteps
    ).to(device)



# ---------------------------------------------------------------------------
# Main training loop
# ---------------------------------------------------------------------------

def train_sana_loop(
    model: SanaTrainingModel,
    ed_optimizer: EveryDreamOptimizer,
    tv: TrainingVariables,
    dataset,
    data_loader,
    log_writer: SummaryWriter,
    device: torch.device,
    args: Namespace,
    sample_generator: SampleGenerator,
    logdir: str,
    log_time: str | None = None,
    plugin_runner=None,
    validator: EveryDreamValidator | None = None,
) -> None:
    """
    Outer training loop: epochs → batches, with periodic save and sample generation.
    """

    global_step = 0

    try:
        from utils.gpu import GPU
        gpu_device = device if device.index is not None else torch.device(device.type, 0)
        gpu = GPU(gpu_device) if device.type == 'cuda' else None
        if device.type == 'cuda':
            torch.cuda.memory._set_allocator_settings("expandable_segments:True")
    except Exception:
        gpu = None

    # Initialise the effective batch size before the first step.
    # run_accumulation_loop() re-evaluates this after each optimizer step.
    tv.desired_effective_batch_size = choose_effective_batch_size(args, 0)

    logging.info(
        f"Effective optimizer batch size: {tv.desired_effective_batch_size} images "
        f"(data batch_size={args.batch_size})"
    )

    training_start_time = time.time()
    epoch_times = []

    epoch_pbar = tqdm(range(args.max_epochs), position=0, leave=True, dynamic_ncols=True)
    epoch_pbar.set_description(f"{Fore.LIGHTCYAN_EX}Epochs{Style.RESET_ALL}")

    append_epoch_log(global_step=tv.global_step, epoch_pbar=epoch_pbar, gpu=gpu, log_writer=log_writer)

    log_data = LogData()
    should_stop = False
    wants_pause = False

    if args.debug_save_memory_snapshots and torch.cuda.is_available():
        snapshot_dir = os.path.join(logdir, "memory_snapshots")
        os.makedirs(snapshot_dir, exist_ok=True)
        args._snapshot_dir = snapshot_dir
        torch.cuda.memory._record_memory_history(
            max_entries=100_000,
            #stacks='python',  # skip native symbolization — usually the biggest win
        )
        torch.cuda.memory._dump_snapshot(os.path.join(snapshot_dir, "after_model_load.pickle"))
        logging.info(f" Memory snapshotting enabled → {snapshot_dir}")

    plugin_runner.run_on_training_start(
        log_folder=logdir,
        project_name=args.project_name,
        max_epochs=args.max_epochs,
    )

    epoch = 0
    for epoch in range(args.max_epochs):
        epoch_start_time = time.time()
        # Reset stratified timestep buffer at each epoch boundary (matches train.py)
        tv.remaining_stratified_timesteps = None

        plugin_runner.run_on_epoch_start(
            epoch=epoch,
            global_step=tv.global_step,
            epoch_length=len(data_loader),
            project_name=args.project_name,
            log_folder=logdir,
            data_root=args.data_root,
        )

        dataset.shuffle(epoch_n=epoch, max_epochs=args.max_epochs)
        sample_generator.on_epoch_start(epoch, global_step, epoch_length = len(data_loader))
        steps_pbar = tqdm(data_loader, desc=f"Step")

        epoch_len = len(data_loader)
        validation_steps = (
            [] if validator is None
            else validator.get_validation_step_indices(epoch, epoch_len)
        )
        local_step = 0

        for full_batch in steps_pbar:
            tv.global_step = global_step

            _update_tv_for_batch(tv, full_batch, args)

            plugin_runner.run_on_step_start(
                epoch=epoch,
                global_step=global_step,
                local_step=local_step,
                num_samples=tv.total_trained_samples_count,
                project_name=args.project_name,
                log_writer=log_writer,
                log_folder=logdir,
                data_root=args.data_root,
                batch=full_batch,
            )

            step_start_time = time.time()
            train_progress_01 = compute_train_process_01(
                epoch=epoch,
                step=local_step,
                steps_per_epoch=epoch_len,
                max_epochs=args.max_epochs,
                max_global_steps=args.max_steps
            )

            train_sana_step(
                full_batch=full_batch,
                model=model,
                tv=tv,
                ed_optimizer=ed_optimizer,
                log_data=log_data,
                steps_pbar=steps_pbar,
                device=device,
                args=args,
                plugin_runner=plugin_runner,
                log_writer=log_writer,
                train_progress_01=train_progress_01
            )

            ed_optimizer.notify_step()

            if args.param_drift_every and tv.global_step % args.param_drift_every == 0:
                _record_param_drift(model, tv.global_step, log_writer, logdir)

            log_step_opt = args.log_step_optimizer if args.log_step_optimizer is not None else args.log_step
            if (tv.global_step + 1) % log_step_opt == 0:
                ed_optimizer.flush_optimizer_logs(tv.global_step)
                do_log_step_optimizer(args, ed_optimizer, log_writer, tv)

            images_per_sec = full_batch["image"].shape[0] / (time.time() - step_start_time)
            log_data.images_per_sec_log_step.append(images_per_sec)

            if (tv.global_step + 1) % args.log_step == 0:
                logs = do_log_step(args, ed_optimizer, log_data, logdir, log_writer, model, tv)
                append_epoch_log(global_step=tv.global_step, epoch_pbar=epoch_pbar, gpu=gpu, log_writer=log_writer, **logs)
                torch.cuda.empty_cache()

            do_validate = bool(
                validator and (
                    local_step in validation_steps
                    or check_semaphore_file_and_unlink(WANT_VALIDATION_SEMAPHORE_FILE)
                )
            )
            if do_validate:
                _run_sana_validation(
                    validator=validator,
                    model=model,
                    global_step=tv.global_step,
                    args=args,
                    device=device,
                    sample_generator=sample_generator,
                    context_label=f"step {tv.global_step}",
                )

            if global_step > 0 and global_step % args.save_every == 0:
                save_path = os.path.join(logdir, f"gs{global_step}")
                save_sana_model(save_path, model=model, optimizer=ed_optimizer, global_step=global_step,
                                num_samples=tv.total_trained_samples_count, lora=args.lora)

            user_wants_samples = check_semaphore_file_and_unlink(WANT_SAMPLES_SEMAPHORE_FILE)
            user_wants_otherema_samples = check_semaphore_file_and_unlink(WANT_SAMPLES_OTHEREMA_SEMAPHORE_FILE)
            if user_wants_samples or user_wants_otherema_samples or sample_generator.should_generate_samples(tv.global_step, local_step=local_step):
                generate_samples(model=model, sample_generator=sample_generator,
                                 global_step=global_step, batch=full_batch,
                                 args=args, device=device, log_folder=logdir,
                                 log_time=log_time, train_dtype=model.dtype,
                                 vae_dtype=None, swap_ema_requested=user_wants_otherema_samples)

            def plugin_runner_save_fn(path: str, step: int, num_samples: int) -> None:
                save_sana_model(path, model=model, optimizer=ed_optimizer, global_step=step,
                                num_samples=num_samples, lora=args.lora)

            plugin_runner.run_on_step_end(
                epoch=epoch,
                global_step=global_step,
                local_step=local_step,
                num_samples=tv.total_trained_samples_count,
                project_name=args.project_name,
                log_writer=log_writer,
                log_folder=logdir,
                data_root=args.data_root,
                batch=full_batch,
                save_fn=plugin_runner_save_fn,
            )

            global_step += 1
            local_step += 1

            should_save = False
            should_save_optimizer = args.save_optimizer
            if args.max_steps is not None and global_step >= args.max_steps:
                logging.info(f"Reached max_steps={args.max_steps}, stopping.")
                should_stop = True
                should_save = True

            def is_first_step_of_save_epoch(every_n_epochs, start_epoch=0):
                if every_n_epochs is None or every_n_epochs < 1:
                    return False
                return (epoch > 0 and epoch % every_n_epochs == 0 and local_step == 0 and
                        start_epoch <= epoch < args.max_epochs)
            if is_first_step_of_save_epoch(args.save_every_n_epochs, start_epoch=args.save_ckpts_from_n_epochs):
                logging.info(f" Saving model, {args.save_every_n_epochs} epochs at step {tv.global_step}")
                should_save = True

            if check_semaphore_file_and_unlink(STOP_SEMAPHORE_FILE):
                should_stop = True
            if check_semaphore_file_and_unlink(SAVE_FULL_SEMAPHORE_FILE):
                should_save = True
            if check_semaphore_file_and_unlink(SAVE_FULL_AND_STOP_SEMAPHORE_FILE):
                should_save = True
                should_stop = True
            if check_semaphore_file_and_unlink(SAVE_FULL_WITH_OPTIMIZER_AND_STOP_SEMAPHORE_FILE):
                should_save = True
                should_stop = True
                should_save_optimizer = True
            if check_semaphore_file_and_unlink(SAVE_FULL_WITH_OPTIMIZER_SEMAPHORE_FILE):
                should_save = True
                should_save_optimizer = True
            if check_semaphore_file_and_unlink(PAUSE_TRAINING_SEMAPHORE_FILE):
                logging.info("pause_training.semaphore detected — pausing after this step")
                wants_pause = True

            if should_save:
                logging.info("Save requested -> saving")
                ckpt_path = _make_ckpt_path(logdir, args, epoch, tv)
                save_sana_model(ckpt_path, model=model, optimizer=ed_optimizer if should_save_optimizer else None,
                                global_step=global_step, num_samples=tv.total_trained_samples_count, lora=args.lora)
            if should_stop:
                logging.info("Stop requested -> stopping")
                break

            if wants_pause:
                dist_barrier()

                save_path = _make_ckpt_path(logdir, args, epoch, tv)
                save_sana_model(save_path, model=model, optimizer=ed_optimizer,
                                global_step=global_step, num_samples=tv.total_trained_samples_count, lora=args.lora)
                logging.info(f"Checkpoint saved to {save_path}")

                unload_model_for_pause(model)
                logging.info("Training paused — create resume_training.semaphore to continue")

                while not check_semaphore_file_and_unlink(RESUME_TRAINING_SEMAPHORE_FILE):
                    time.sleep(1)

                dist_barrier()

                reload_model_for_resume(model, device, model.dtype, None, args)
                logging.info("Training resumed")

                wants_pause = False


        epoch_pbar.update(1)
        if len(log_data.loss_epoch) > 0:
            loss_epoch = sum(log_data.loss_epoch) / len(log_data.loss_epoch)
            log_writer.add_scalar(tag="loss/epoch", scalar_value=loss_epoch, global_step=tv.global_step)

        plugin_runner.run_on_epoch_end(
            epoch=epoch,
            global_step=tv.global_step,
            project_name=args.project_name,
            log_folder=logdir,
            data_root=args.data_root,
        )

        gc.collect()

        elapsed_epoch_time = (time.time() - epoch_start_time) / 60
        epoch_times.append(dict(epoch=epoch, time=elapsed_epoch_time))
        log_writer.add_scalar(
            "performance/minutes per epoch", elapsed_epoch_time, tv.global_step
        )

        if should_stop:
            break

    plugin_runner.run_on_training_end(
        log_folder=logdir,
        project_name=args.project_name,
        global_step=tv.global_step,
    )

    logging.info("SANA training complete.")

    final_ckpt_path = _make_ckpt_path(logdir, args, epoch, tv)
    save_sana_model(final_ckpt_path, model=model, optimizer=ed_optimizer, global_step=global_step,
                    num_samples=tv.total_trained_samples_count, lora=args.lora)

    if sample_generator.generate_end_samples:
        logging.info(f" * generating final samples...")
        _, batch = next(enumerate(data_loader))
        generate_samples(model=model, sample_generator=sample_generator,
                         global_step=tv.global_step, batch=batch,
                         args=args, device=device, log_folder=logdir,
                         log_time=log_time, train_dtype=model.dtype,
                         vae_dtype=None)
    else:
        logging.info(" * end-of-run samples disabled (generate_end_samples=false) — skipping")

    total_elapsed_time = time.time() - training_start_time
    logging.info(f"{Fore.CYAN}Training complete{Style.RESET_ALL}")
    logging.info(f"Total training time took {total_elapsed_time / 60:.2f} minutes, total steps: {tv.global_step}")
    logging.info(f"Average epoch time: {np.mean([t['time'] for t in epoch_times]):.2f} minutes")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main_sana() -> None:
    """
    Main SANA training entry point. Wires together argument parsing, model
    loading, data pipeline, optimiser, training variables, logging, and the
    training loop.
    """
    import os
    os.environ["TOKENIZERS_PARALLELISM"] = "false"

    import pprint
    args = parse_sana_args()
    from utils.train_args import validate_self_flow_ema_args
    validate_self_flow_ema_args(args)
    log_time, log_folder = setup_local_logger(args)

    if args.debug_log_on_nan:
        torch.autograd.set_detect_anomaly(True)

    set_seed(args.seed)
    if getattr(args, "debug_dump_dir", None):
        # Must run BEFORE the dataloader spawns workers (fork inherits this state).
        stage_dump.set_dump_dir(os.path.join(args.debug_dump_dir, "ours"))

    if getattr(args, "sana_harness_video_frames", "ed") == "official":
        # Harness frame parity (bead 2up.3) — must also run before workers spawn
        # (module state is fork-inherited, same mechanism as stage_dump).
        from data import video_train_item
        video_train_item.set_harness_frames_mode("official")
        logging.info(" * [sana harness] video frames path = OFFICIAL parity "
                     "(first-N consecutive frames, float bilinear fill-crop)")

    if getattr(args, "sana_harness_no_tf32", False):
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cuda.matmul.allow_tf32 = False
        logging.info(" * [sana harness] TF32 disabled (cudnn convs + cuda matmuls) "
                     "— pair with run_official_step.py --no-tf32")

    print(" Args:")
    pprint.pprint(vars(args))

    device = torch.device(
        "cuda" if torch.cuda.is_available()
        else "mps" if torch.backends.mps.is_available()
        else "cpu"
    )

    logging.info(f"Loading SANA model from {args.model_id}...")
    if args.debug_no_load_model:
        logging.warning("--debug_no_load_model passed - not loading model!")
        model = SanaTrainingModel(
            noise_scheduler=None,
            text_encoder=None,
            tokenizer=None,
            transformer=None,
            vae=None,
            model_id=args.model_id,
        )
    else:
        model = load_sana_model(args)
        _maybe_dump_sigma_schedule(args, model.noise_scheduler)

        if get_use_ema_decay_training(args):
            _init_sana_ema(model, args, device, log_folder)
        else:
            model.transformer_ema = None
            model.ema_working_dir = None
            model.lora_ema = None

        # Optional frozen reference for DPO (stable KL anchor, prevents collapse).
        dpo_ref = getattr(args, 'dpo_reference', None)
        if dpo_ref is not None:
            import copy as _copy
            import safetensors.torch as _st
            from diffusers import SanaTransformer2DModel as _STM
            logging.info(f"DPO: setting up frozen reference from {dpo_ref!r}")
            if dpo_ref == 'frozen':
                ref = _copy.deepcopy(model.transformer)
            else:
                # path to a safetensors file: clone arch, load weights
                ref = _copy.deepcopy(model.transformer)
                sd = _st.load_file(dpo_ref, device='cpu')
                missing, unexpected = ref.load_state_dict(sd, strict=False)
                if missing:
                    logging.warning(f"DPO ref load: missing keys (first 5): {missing[:5]}")
                if unexpected:
                    logging.warning(f"DPO ref load: unexpected keys (first 5): {unexpected[:5]}")
                del sd
            ref = ref.to(device, dtype=model.transformer.dtype)
            ref.requires_grad_(False)
            ref.eval()
            model.dpo_reference_transformer = ref
            logging.info("DPO: frozen reference ready")

        if not _is_dispatched(model.transformer):
            model.transformer.to(device)
        if model.self_flow_proj_head is not None:
            model.self_flow_proj_head.to(device)
        if model.teacher_transformer is not None:
            model.teacher_transformer.to(device)
        if model.transformer_ema is not None:
            model.transformer_ema.to(device)
        if not _is_dispatched(model.text_encoder):
            if not args.offload_text_encoder:
                model.text_encoder.to(device)
        if not args.offload_vae and not _is_dispatched(model.vae):
            model.vae.to(device)

        if args.gradient_checkpointing:
            model.transformer.enable_gradient_checkpointing()

    if not os.path.exists(args.optimizer_config):
        raise FileNotFoundError(
            f"Optimizer config not found: {args.optimizer_config}. "
            "Pass --optimizer_config pointing to a valid JSON file (e.g. optimizer.json)."
        )
    with open(args.optimizer_config) as f:
        optimizer_config = json.load(f)


    if args.plugins is not None:
        plugins = [load_plugin(name) for name in args.plugins]
    else:
        logging.info("No plugins specified")
        plugins = []
    plugin_runner = PluginRunner(plugins=plugins)
    plugin_runner.run_on_model_load(unet=model.unet, text_encoder=model.text_encoder, tokenizer=model.tokenizer, optimizer_config=optimizer_config)

    if args.cache_text_embeddings:
        if any(type(p).__name__ == 'TextualInversionPlugin' for p in plugin_runner.plugins):
            logging.warning(" * Disabling text embedding cache: textual_inversion plugin active")
            args.cache_text_embeddings = False

    log_writer = SummaryWriter(log_dir=log_folder, flush_secs=20)

    logging.info(f"Building data loader for resolutions: {args.resolution}")
    image_source_items = _resolve_sana_source_items(args)
    validator, image_source_items = _build_sana_validator(
        args=args,
        image_source_items=image_source_items,
        model=model,
        log_writer=log_writer,
    )
    dataset, data_loader = build_sana_data_loader(
        args,
        seed=args.seed,
        plugin_runner=plugin_runner,
        image_source_items=image_source_items,
    )
    dataset.text_encoder_name = _encoder_short_name(model.text_encoder)
    dataset.cache_text_embeddings = args.cache_text_embeddings
    dataset.clean_stale_embeddings = args.clean_stale_embeddings
    epoch_len = len(data_loader)

    # ── EMA strength target → decay rate derivation ───────────────────────
    if get_use_ema_decay_training(args):
        if args.ema_strength_target is not None:
            total_number_of_steps: float = epoch_len * args.max_epochs
            args.ema_decay_rate = args.ema_strength_target ** (1.0 / total_number_of_steps)
            logging.info(
                f"ema_strength_target={args.ema_strength_target} → "
                f"ema_decay_rate={args.ema_decay_rate:.8f} over {total_number_of_steps:.0f} steps)"
            )

    # Dump args + optimizer config next to the TensorBoard event file
    log_args(log_writer, args, optimizer_config, log_folder, log_time)

    ed_optimizer = EveryDreamOptimizer(
        args=args,
        optimizer_config=optimizer_config,
        model=model,
        epoch_len=epoch_len,
        plugin_runner=plugin_runner,
        log_writer=log_writer,
    )

    tv = setup_sana_training_variables(args)

    sample_generator = SampleGenerator(
        log_folder=log_folder,
        log_writer=log_writer,
        default_resolution=args.resolution[0],
        config_file_path=args.sample_prompts,
        batch_size=1,
        default_seed=args.seed,
        default_sample_steps=args.sample_steps,
        is_video=getattr(args, 'is_video', False),
        video_frames=getattr(args, 'video_frames', 81),
        video_fps=getattr(args, 'video_fps', 16),
    )

    logging.info(
        f"Starting SANA training — log_folder={log_folder}, "
        f"model={args.model_id}, "
        f"resolutions={args.resolution}, "
        f"batch_size={args.batch_size}"
    )

    _is_main = True # multiprocess placeholder
    if validator and not args.no_initial_validation and _is_main:
        _run_sana_validation(
            validator=validator,
            model=model,
            global_step=0,
            args=args,
            device=device,
            sample_generator=sample_generator,
            context_label="initial validation step",
        )

    if _is_main and sample_generator.generate_pretrain_samples:
        _, batch = next(enumerate(data_loader))
        generate_samples(model=model, sample_generator=sample_generator,
                         global_step=0, batch=batch,
                         args=args, device=device, log_folder=log_folder,
                         log_time=log_time, train_dtype=model.dtype,
                         vae_dtype=None)

    train_sana_loop(
        model=model,
        ed_optimizer=ed_optimizer,
        tv=tv,
        dataset=dataset,
        data_loader=data_loader,
        log_writer=log_writer,
        device=device,
        args=args,
        sample_generator=sample_generator,
        logdir=log_folder,
        log_time=log_time,
        plugin_runner=plugin_runner,
        validator=validator,
    )

    log_writer.close()

def _make_ckpt_path(logdir, args, epoch, tv: TrainingVariables):
    return os.path.join(logdir, 'ckpts',
                 f"{args.project_name}-ep{epoch:02}-gs{tv.global_step:05}-n{tv.total_trained_samples_count:06}")


def _do_post_optimizer_ema_update(model: SanaTrainingModel, tv: TrainingVariables, device, args: argparse.Namespace):
    # ── Main EMA update (self-flow teacher IS the main EMA) ──────
    if get_use_ema_decay_training(args):
        samples_since_ema = tv.total_trained_samples_count - tv.last_ema_total_trained_samples_count
        steps_since_ema = samples_since_ema / args.batch_size
        if steps_since_ema > args.ema_update_interval:
            effective_ema_decay_rate = args.ema_decay_rate ** samples_since_ema
            if model.lora_ema is not None:
                # ── Adapter-params-only EMA (LoRA) ──
                for comp, ema_state in model.lora_ema.items():
                    update_lora_ema(
                        getattr(model, comp), ema_state,
                        effective_ema_decay_rate,
                        default_device=device, ema_device=args.ema_device,
                    )
            elif model.ema_working_dir is not None:
                _f = os.path.join(model.ema_working_dir, "transformer_ema.safetensors")
                update_ema_disk(model.transformer, _f, effective_ema_decay_rate)
            else:
                update_ema(
                    model.transformer, model.transformer_ema,
                    effective_ema_decay_rate,
                    default_device=device, ema_device=args.ema_device,
                )
            tv.last_ema_total_trained_samples_count = tv.total_trained_samples_count


if __name__ == "__main__":
    main_sana()
