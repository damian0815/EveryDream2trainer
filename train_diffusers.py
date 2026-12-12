"""
train_diffusers.py — Generic modern-diffusers training entry point for EveryDream2trainer.

Drives any model registered in ``model/bases.py`` (SANA image, SANA video, Z-Image,
Krea2, etc.) from its declarative ``TrainBaseSpec`` without model-specific branches.

Reuses:
  - model/bases.py                               (TrainBaseSpec registry & detect_base)
  - model/diffusers_training_model.py            (DiffusersTrainingModel, load/save)
  - core/conditioning.py, core/latents.py,       (spec-driven dispatch tables)
    core/loss_diffusers.py
  - core/step.py::run_accumulation_loop          (nibble/accumulation/backward/step)
  - EveryDreamBatch / DataLoaderMultiAspect      (multi-aspect bucketing)
  - EveryDreamOptimizer                          (AdamW, CAME, Prodigy, ...)
  - utils/train_args.py                          (shared CLI / JSON config parser)
  - SampleGenerator / core/sample_generation.py  (sample generation + TensorBoard)
"""
import argparse
import contextlib
import copy
import gc
import json
import logging
import os
import pprint
import random
import shutil
import time
import traceback
from argparse import Namespace

import numpy as np
import safetensors.torch
import torch
import torch.nn.functional as F
from accelerate.utils import set_seed
from colorama import Fore, Style
from torch.utils.tensorboard import SummaryWriter
from tqdm.auto import tqdm

import data.aspects as aspects_module
from core.conditioning import (ConditioningBatch, apply_y_buffer_cond_dropout,
                               encode_conditioning, encode_null_conditioning,
                               uses_y_buffer_cond_dropout)
from core.flow_match_model import TrainFlowMatchEulerDiscreteScheduler
from core.latents import encode_latents
from core.log import LogData, append_epoch_log, do_log_step, do_log_step_optimizer, log_args, setup_local_logger
from core.lora import init_lora_ema, update_lora_ema
from core.loss import apply_negative_loss_hinge, build_self_flow_latents, get_multirank_stratified_random_timesteps
from core.loss_diffusers import _forward_fn_for, compute_diffusers_dpo_loss, compute_diffusers_loss
from core.noise_permutation import do_hungarian_noise_permutation, matched_noise_errors
from core.sample_generation import generate_samples
from core.self_flow import compute_self_flow_loss, get_self_flow_modules
from core.semaphore_files import (
    PAUSE_TRAINING_SEMAPHORE_FILE,
    RESUME_TRAINING_SEMAPHORE_FILE,
    SAVE_FULL_AND_STOP_SEMAPHORE_FILE,
    SAVE_FULL_SEMAPHORE_FILE,
    SAVE_FULL_WITH_OPTIMIZER_AND_STOP_SEMAPHORE_FILE,
    SAVE_FULL_WITH_OPTIMIZER_SEMAPHORE_FILE,
    STOP_SEMAPHORE_FILE,
    WANT_SAMPLES_OTHEREMA_SEMAPHORE_FILE,
    WANT_SAMPLES_SEMAPHORE_FILE,
    WANT_VALIDATION_SEMAPHORE_FILE,
    check_semaphore_file_and_unlink,
)
from core.step import (
    _dump_memory_snapshot,
    choose_effective_batch_size,
    compute_train_process_01,
    get_best_match_resolution,
    get_uniform_timesteps,
    pause_memory_history,
    repeat_with_oom_handling,
    run_accumulation_loop,
)
from core.teacher_lambda import get_teacher_lambda
from data.dataset import select_caption_variants
from data.every_dream_validation import EveryDreamValidator, ValidationStepResult
from data.resolve_items import resolve_image_source_items
from model.bases import VALID_QUANT_MODES, TrainBaseSpec, detect_base
from model.diffusers_training_model import (
    DiffusersTrainingModel,
    _is_dispatched,
    load_diffusers_model,
    save_diffusers_model,
)
from model.ema import update_ema, update_ema_disk
from model.training_model import TrainingVariables, find_last_checkpoint, find_last_lora, get_use_ema_decay_training
from optimizer.optimizers import EveryDreamOptimizer
from plugins.plugins import PluginRunner, load_plugin
from utils import stage_dump
from utils.distributed import barrier as dist_barrier
from utils.model_offload import reload_model_for_resume, unload_model_for_pause
from utils.sample_generator import SampleGenerator
from utils.stage_dump import Stage
from utils.train_args import parse_train_args, validate_self_flow_ema_args


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main_diffusers(
    args: Namespace | None = None,
    spec: TrainBaseSpec | None = None,
) -> None:
    """Main generic diffusers training entry point.

    Wires together argument parsing, spec detection, up-front feature-gate
    validation, model loading, data pipeline, optimizer, logging, and the
    training loop.
    """
    os.environ["TOKENIZERS_PARALLELISM"] = "false"

    if args is None:
        args, spec = parse_diffusers_args()
    elif spec is None:
        spec = resolve_base_spec(args)
        validate_diffusers_feature_gates(args, spec)

    validate_self_flow_ema_args(args)
    log_time, log_folder = setup_local_logger(args)

    if args.debug_log_on_nan:
        torch.autograd.set_detect_anomaly(True)

    set_seed(args.seed)
    _apply_harness_startup_hooks(args)

    print(" Args:")
    pprint.pprint(vars(args))

    device = _select_device()
    model = _load_and_prepare_model(args, spec, device, log_folder)

    optimizer_config = _load_optimizer_config(args.optimizer_config)
    plugin_runner = _build_plugin_runner(args, model, optimizer_config)
    log_writer = SummaryWriter(log_dir=log_folder, flush_secs=20)

    logging.info(f"Building data loader for resolutions: {args.resolution} (resolution_step={spec.resolution_step})")
    image_source_items = _resolve_diffusers_source_items(args, spec)
    validator, image_source_items = _build_diffusers_validator(
        args=args,
        spec=spec,
        image_source_items=image_source_items,
        model=model,
        log_writer=log_writer,
    )
    dataset, data_loader = build_diffusers_data_loader(
        args=args,
        spec=spec,
        seed=args.seed,
        plugin_runner=plugin_runner,
        image_source_items=image_source_items,
    )
    epoch_len = len(data_loader)

    if get_use_ema_decay_training(args) and args.ema_strength_target is not None:
        total_number_of_steps: float = epoch_len * args.max_epochs
        args.ema_decay_rate = args.ema_strength_target ** (1.0 / total_number_of_steps)
        logging.info(
            f"ema_strength_target={args.ema_strength_target} -> "
            f"ema_decay_rate={args.ema_decay_rate:.8f} over {total_number_of_steps:.0f} steps"
        )

    log_args(log_writer, args, optimizer_config, log_folder, log_time)

    ed_optimizer = EveryDreamOptimizer(
        args=args,
        optimizer_config=optimizer_config,
        model=model,
        epoch_len=epoch_len,
        plugin_runner=plugin_runner,
        log_writer=log_writer,
    )
    tv = setup_diffusers_training_variables(args)

    sample_generator = SampleGenerator(
        log_folder=log_folder,
        log_writer=log_writer,
        default_resolution=args.resolution[0],
        config_file_path=args.sample_prompts,
        batch_size=1,
        default_seed=args.seed,
        default_sample_steps=args.sample_steps,
        is_video=spec.is_video,
        video_frames=getattr(args, "video_frames", 81),
        video_fps=getattr(args, "video_fps", 16),
    )

    logging.info(
        f"Starting {spec.id} training — log_folder={log_folder}, "
        f"model={args.model_id}, resolutions={args.resolution}, batch_size={args.batch_size}"
    )

    _is_main = True
    if validator and not args.no_initial_validation and _is_main:
        _run_diffusers_validation(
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
        generate_samples(
            model=model,
            sample_generator=sample_generator,
            global_step=0,
            batch=batch,
            args=args,
            device=device,
            log_folder=log_folder,
            log_time=log_time,
            train_dtype=model.dtype,
            vae_dtype=None,
        )

    train_diffusers_loop(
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


# ---------------------------------------------------------------------------
# Outer training loop
# ---------------------------------------------------------------------------

def train_diffusers_loop(
    model: DiffusersTrainingModel,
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
    step_fn=None,
    save_fn=None,
    validate_fn=None,
) -> None:
    """Outer training loop: epochs -> batches, with periodic saves, validation, and samples."""
    step_fn = step_fn or train_diffusers_step
    save_fn = save_fn or save_diffusers_model
    validate_fn = validate_fn or _run_diffusers_validation
    global_step = 0
    gpu = _init_gpu_monitor(device)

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
        torch.cuda.memory._record_memory_history(max_entries=100_000)
        torch.cuda.memory._dump_snapshot(os.path.join(snapshot_dir, "after_model_load.pickle"))
        logging.info(f" Memory snapshotting enabled -> {snapshot_dir}")

    if plugin_runner is not None:
        plugin_runner.run_on_training_start(
            log_folder=logdir,
            project_name=args.project_name,
            max_epochs=args.max_epochs,
        )

    epoch = 0
    for epoch in range(args.max_epochs):
        epoch_start_time = time.time()
        tv.remaining_stratified_timesteps = None

        if plugin_runner is not None:
            plugin_runner.run_on_epoch_start(
                epoch=epoch,
                global_step=tv.global_step,
                epoch_length=len(data_loader),
                project_name=args.project_name,
                log_folder=logdir,
                data_root=args.data_root,
            )

        dataset.shuffle(epoch_n=epoch, max_epochs=args.max_epochs)
        sample_generator.on_epoch_start(epoch, global_step, epoch_length=len(data_loader))
        steps_pbar = tqdm(data_loader, desc="Step")

        epoch_len = len(data_loader)
        validation_steps = (
            [] if validator is None
            else validator.get_validation_step_indices(epoch, epoch_len)
        )
        local_step = 0

        for full_batch in steps_pbar:
            tv.global_step = global_step
            _update_tv_for_batch(tv, full_batch, args)

            if plugin_runner is not None:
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
                max_global_steps=args.max_steps,
            )

            step_fn(
                full_batch=full_batch,
                model=model,
                tv=tv,
                ed_optimizer=ed_optimizer,
                log_data=log_data,
                steps_pbar=steps_pbar,
                device=device,
                args=args,
                train_progress_01=train_progress_01,
                plugin_runner=plugin_runner,
                log_writer=log_writer,
            )

            ed_optimizer.notify_step()

            if args.param_drift_every and tv.global_step % args.param_drift_every == 0:
                _record_param_drift(model, tv.global_step, log_writer, logdir)

            log_step_opt = args.log_step_optimizer if args.log_step_optimizer is not None else args.log_step
            if (tv.global_step + 1) % log_step_opt == 0:
                ed_optimizer.flush_optimizer_logs(tv.global_step)
                do_log_step_optimizer(args, ed_optimizer, log_writer, tv)

            images_per_sec = full_batch["image"].shape[0] / max(time.time() - step_start_time, 1e-6)
            log_data.images_per_sec_log_step.append(images_per_sec)

            if (tv.global_step + 1) % args.log_step == 0:
                logs = do_log_step(args, ed_optimizer, log_data, logdir, log_writer, model, tv)
                append_epoch_log(global_step=tv.global_step, epoch_pbar=epoch_pbar, gpu=gpu, log_writer=log_writer, **logs)
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

            do_validate = bool(
                validator and (
                    local_step in validation_steps
                    or check_semaphore_file_and_unlink(WANT_VALIDATION_SEMAPHORE_FILE)
                )
            )
            if do_validate:
                validate_fn(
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
                save_fn(
                    save_path,
                    model=model,
                    optimizer=ed_optimizer,
                    global_step=global_step,
                    num_samples=tv.total_trained_samples_count,
                    lora=args.lora,
                )

            user_wants_samples = check_semaphore_file_and_unlink(WANT_SAMPLES_SEMAPHORE_FILE)
            user_wants_otherema_samples = check_semaphore_file_and_unlink(WANT_SAMPLES_OTHEREMA_SEMAPHORE_FILE)
            if user_wants_samples or user_wants_otherema_samples or sample_generator.should_generate_samples(tv.global_step, local_step=local_step):
                generate_samples(
                    model=model,
                    sample_generator=sample_generator,
                    global_step=global_step,
                    batch=full_batch,
                    args=args,
                    device=device,
                    log_folder=logdir,
                    log_time=log_time,
                    train_dtype=model.dtype,
                    vae_dtype=None,
                    swap_ema_requested=user_wants_otherema_samples,
                )

            def plugin_runner_save_fn(path: str, step: int, num_samples: int) -> None:
                save_fn(
                    path,
                    model=model,
                    optimizer=ed_optimizer,
                    global_step=step,
                    num_samples=num_samples,
                    lora=args.lora,
                )

            if plugin_runner is not None:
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

            # Snapshot the epoch-cadence test BEFORE the counters advance.
            # `local_step == 0` means "this is the epoch's first step", which is
            # only true here; asking it after `local_step += 1` made the check
            # unreachable, so --save_every_n_epochs silently never fired in
            # train_diffusers.py (bd EveryDream2trainer-fmd).
            epoch_save_due = _is_first_step_of_save_epoch(epoch, local_step, args)

            global_step += 1
            local_step += 1

            should_save = False
            should_save_optimizer = args.save_optimizer
            if args.max_steps is not None and global_step >= args.max_steps:
                logging.info(f"Reached max_steps={args.max_steps}, stopping.")
                should_stop = True
                should_save = True

            if epoch_save_due:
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
                save_fn(
                    ckpt_path,
                    model=model,
                    optimizer=ed_optimizer if should_save_optimizer else None,
                    global_step=global_step,
                    num_samples=tv.total_trained_samples_count,
                    lora=args.lora,
                )
            if should_stop:
                logging.info("Stop requested -> stopping")
                break

            if wants_pause:
                dist_barrier()
                save_path = _make_ckpt_path(logdir, args, epoch, tv)
                save_fn(
                    save_path,
                    model=model,
                    optimizer=ed_optimizer,
                    global_step=global_step,
                    num_samples=tv.total_trained_samples_count,
                    lora=args.lora,
                )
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

        if plugin_runner is not None:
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
        log_writer.add_scalar("performance/minutes per epoch", elapsed_epoch_time, tv.global_step)

        if should_stop:
            break

    if plugin_runner is not None:
        plugin_runner.run_on_training_end(
            log_folder=logdir,
            project_name=args.project_name,
            global_step=tv.global_step,
        )

    logging.info(f"{model.spec.id} training complete.")

    final_ckpt_path = _make_ckpt_path(logdir, args, epoch, tv)
    save_fn(
        final_ckpt_path,
        model=model,
        optimizer=ed_optimizer,
        global_step=global_step,
        num_samples=tv.total_trained_samples_count,
        lora=args.lora,
    )

    if sample_generator.generate_end_samples:
        logging.info(" * generating final samples...")
        _, batch = next(enumerate(data_loader))
        generate_samples(
            model=model,
            sample_generator=sample_generator,
            global_step=tv.global_step,
            batch=batch,
            args=args,
            device=device,
            log_folder=logdir,
            log_time=log_time,
            train_dtype=model.dtype,
            vae_dtype=None,
        )
    else:
        logging.info(" * end-of-run samples disabled (generate_end_samples=false) — skipping")

    total_elapsed_time = time.time() - training_start_time
    logging.info(f"{Fore.CYAN}Training complete{Style.RESET_ALL}")
    logging.info(f"Total training time took {total_elapsed_time / 60:.2f} minutes, total steps: {tv.global_step}")
    if epoch_times:
        logging.info(f"Average epoch time: {np.mean([t['time'] for t in epoch_times]):.2f} minutes")


# ---------------------------------------------------------------------------
# Per-step training
# ---------------------------------------------------------------------------

def train_diffusers_step(
    full_batch: dict,
    model: DiffusersTrainingModel,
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
    """One batch training step: null conditioning, VAE encode, noise, then nibble accumulation."""
    stage_dump.set_current_step(tv.global_step)
    spec = model.spec
    backbone = getattr(model, spec.backbone_attr)

    caption_variants = select_caption_variants(
        full_batch["captions"],
        requested_variants=args.caption_variants,
    )
    assert len(caption_variants) == 1
    caption_variant = caption_variants[0]
    del caption_variants

    if args.debug_save_memory_snapshots:
        _dump_memory_snapshot(
            os.path.join(getattr(args, "_snapshot_dir", "."), f"gs{tv.global_step:06d}.pickle")
        )

    # Pre-encode null conditioning once for this step. SANA y_buffer parity
    # mode (core/conditioning) drops to the trained buffer instead, so the
    # re-encode — and the text encoder wake-up it costs — is skipped.
    y_buffer_drop = uses_y_buffer_cond_dropout(model, args)
    null_cond = None
    if not y_buffer_drop:
        model.load_textenc_to_device(device)
        null_cond = encode_null_conditioning(model, device)
        if args.offload_text_encoder:
            model.load_textenc_to_device("cpu")

    # Whole-batch VAE encode + noise (enables full-batch Hungarian matching)
    latent_norm_override = getattr(args, "latent_norm", None)
    latent_sample_override = getattr(args, "latent_sample", None)

    model.load_vae_to_device(device)
    clean_latents = repeat_with_oom_handling(
        initial_slice_size=tv.forward_slice_size,
        callback=lambda sz: encode_latents(
            model,
            full_batch["image"],
            device,
            slice_size=sz,
            latent_norm_override=latent_norm_override,
            latent_sample_override=latent_sample_override,
        ),
        oom_log_info=f"OOM gs:{tv.global_step} {spec.id} VAE encode full batch",
    )
    if args.offload_vae:
        model.load_vae_to_device("cpu")

    noise_full = _draw_training_noise(clean_latents, args, log_data)
    full_batch["clean_latents"] = clean_latents
    full_batch["noise"] = noise_full

    def nibble_loss_fn(nibble: dict) -> torch.Tensor:
        n = nibble["image"].shape[0]
        captions = nibble["captions"][caption_variant]

        # 1. Live text conditioning (no JIT cache; offline precaching handled by bd iic)
        ti_active = plugin_runner is not None and any(
            type(p).__name__ == "TextualInversionPlugin" for p in plugin_runner.plugins
        )
        ti_grad_ctx = torch.enable_grad() if ti_active else contextlib.nullcontext()
        mem_pause_ctx = pause_memory_history() if torch.cuda.is_available() else contextlib.nullcontext()
        with torch.no_grad(), mem_pause_ctx, ti_grad_ctx:
            model.load_textenc_to_device(device)
            cond = repeat_with_oom_handling(
                initial_slice_size=tv.forward_slice_size,
                callback=lambda sz: encode_conditioning(model, captions, device, slice_size=sz),
                oom_log_info=f"OOM gs:{tv.global_step}/l:{tv.accumulated_loss_images_count} {spec.id} text encode",
            )
            if args.offload_text_encoder:
                model.load_textenc_to_device("cpu")

        # Conditional dropout
        cd_mask = _sample_cond_dropout_mask(nibble, n, args.cond_dropout, cond.embeds.device)
        if y_buffer_drop:
            # Unconditional even when cd_mask is empty: keeps the trained
            # buffer inside the autograd graph every step (DDP rejects
            # intermittently-unused params); a no-op drop still zeroes its
            # grad contribution without skipping the sync.
            cond = apply_y_buffer_cond_dropout(model, cond, cd_mask)
        elif cd_mask.any():
            cond = cond.apply_cond_dropout(cd_mask, null_cond)

        stage_dump.dump_stage(cond.embeds, Stage.PROMPT_EMBEDS, extra={"captions": [str(c) for c in captions]})
        if cond.mask is not None:
            stage_dump.dump_stage(cond.mask, Stage.PROMPT_EMBEDS, sub="mask")

        if args.debug_save_memory_snapshots:
            _dump_memory_snapshot(
                os.path.join(getattr(args, "_snapshot_dir", "."), f"gs{tv.global_step:06d}.pickle")
            )

        # 2. Precomputed clean latents + noise for this nibble
        nibble_latents = nibble["clean_latents"]
        noise = nibble["noise"]

        # 3. Timesteps
        timesteps = _draw_stratified_timesteps(n, tv, model, args, device)
        stage_dump.dump_stage(timesteps, Stage.TIMESTEPS_SIGMA, sub="t")
        if hasattr(model.noise_scheduler, "get_sigmas_for_timesteps"):
            stage_dump.dump_stage(
                model.noise_scheduler.get_sigmas_for_timesteps(timesteps.cpu()),
                Stage.TIMESTEPS_SIGMA,
                sub="sigma",
            )

        # 4. Main loss
        loss_full, model_pred, target = repeat_with_oom_handling(
            initial_slice_size=tv.forward_slice_size,
            callback=lambda slice_size: compute_diffusers_loss(
                backbone=backbone,
                noise_scheduler=model.noise_scheduler,
                z=nibble_latents,
                cond=cond,
                timesteps=timesteps,
                spec=spec,
                noise=noise,
                slice_size=slice_size,
            ),
            oom_log_info=f"OOM gs:{tv.global_step}/l:{tv.accumulated_loss_images_count} {spec.id} backbone forward",
        )
        mean_dims = list(range(1, len(target.shape)))
        loss_1d = loss_full.mean(dim=mean_dims)

        # Hinge + loss scale
        loss_scale = nibble.get("loss_scale", torch.ones(n, device=device))
        if loss_scale.ndim == 0:
            loss_scale = loss_scale.expand(n)
        loss_1d = apply_negative_loss_hinge(
            loss_1d, (loss_scale < 0).to(loss_1d.device), margin=args.negative_loss_margin
        )
        loss_1d = loss_1d * loss_scale.abs().to(loss_1d.device)

        # 5. Teacher distillation
        teacher_backbone = getattr(model, "teacher_backbone", None)
        if (
            teacher_backbone is not None
            and args.teacher_lambda > 0
            and random.random() < args.teacher_p
        ):
            do_teacher = torch.ones(n, dtype=torch.bool, device=device)
            if args.teacher_timestep_max is not None:
                do_teacher &= timesteps < args.teacher_timestep_max
            if do_teacher.any():
                with torch.no_grad():
                    _, teacher_pred, _ = compute_diffusers_loss(
                        backbone=teacher_backbone,
                        noise_scheduler=model.noise_scheduler,
                        z=nibble_latents,
                        cond=cond,
                        timesteps=timesteps,
                        spec=spec,
                        noise=noise,
                        slice_size=tv.forward_slice_size,
                    )
                l_teacher = F.mse_loss(
                    model_pred.float(), teacher_pred.float(), reduction="none"
                ).mean(dim=list(range(1, model_pred.ndim)))
                teacher_lambda_val = get_teacher_lambda(
                    timesteps, args, noise_scheduler=model.noise_scheduler
                )
                l_teacher[~do_teacher] = 0
                loss_1d = loss_1d + args.teacher_lambda * teacher_lambda_val * l_teacher
                if log_writer is not None:
                    log_writer.add_scalar("loss/teacher", l_teacher.mean().item(), global_step=tv.global_step)
                    log_writer.add_scalar("loss/teacher_lambda", teacher_lambda_val.mean().item(), global_step=tv.global_step)

        if model_pred.ndim == 5:
            _mp, _tg, _lf = model_pred[:, :, 0], target[:, :, 0], loss_full[:, :, 0]
        else:
            _mp, _tg, _lf = model_pred, target, loss_full
        log_data.loss_preview_image = torch.cat(
            [_mp, _tg, _lf], dim=-2
        ).detach().clone().cpu()
        del loss_full

        # 6. Diffusion-DPO RLHF loss
        has_dpo = nibble.get("dpo_bad") is not None
        dpo_ref = getattr(model, "dpo_reference_backbone", None)
        if dpo_ref is None:
            dpo_ref = model.backbone_ema
        if has_dpo and dpo_ref is None:
            logging.warning("DPO requested but no reference model available; skipping DPO this step")
            has_dpo = False
        if has_dpo:
            dpo_bad_images = nibble["dpo_bad"]
            dpo_mask = dpo_bad_images.sum(dim=list(range(1, dpo_bad_images.ndim))) != 0
            if dpo_mask.any():
                if args.offload_vae:
                    model.load_vae_to_device(device)
                z_bad = repeat_with_oom_handling(
                    initial_slice_size=tv.forward_slice_size,
                    callback=lambda sz: encode_latents(
                        model,
                        dpo_bad_images[dpo_mask],
                        device,
                        slice_size=sz,
                        latent_norm_override=latent_norm_override,
                        latent_sample_override=latent_sample_override,
                    ),
                    oom_log_info=f"OOM gs:{tv.global_step} DPO VAE encode bad",
                )
                if args.offload_vae:
                    model.load_vae_to_device("cpu")

                dpo_loss_1d, dpo_info = compute_diffusers_dpo_loss(
                    policy_backbone=backbone,
                    reference_backbone=dpo_ref,
                    noise_scheduler=model.noise_scheduler,
                    z_good=nibble_latents[dpo_mask],
                    z_bad=z_bad,
                    cond=cond.slice(dpo_mask),
                    timesteps=timesteps[dpo_mask],
                    noise=noise[dpo_mask],
                    spec=spec,
                    beta=args.dpo_beta,
                    slice_size=tv.forward_slice_size,
                    model_pred_good=model_pred[dpo_mask],
                    target_good=target[dpo_mask],
                    signal_clip=getattr(args, "dpo_signal_clip", 10.0),
                )
                loss_1d[dpo_mask] = dpo_loss_1d
                if log_writer is not None:
                    log_writer.add_scalar("loss/dpo", dpo_loss_1d.mean().item(), global_step=tv.global_step)
                    log_writer.add_scalar("loss/dpo_signal", dpo_info["dpo_signal"].mean().item(), global_step=tv.global_step)
        del model_pred, target

        # 7. Self-Flow representation loss (gated on spec.capabilities.self_flow_ok)
        has_ema_teacher = model.backbone_ema is not None
        do_self_flow = (
            spec.capabilities.self_flow_ok
            and has_ema_teacher
            and random.random() < args.self_flow_p
        )
        if do_self_flow:
            loss_1d = loss_1d + _compute_step_self_flow_loss(
                model=model,
                backbone=backbone,
                clean_latents=nibble_latents,
                noise=noise,
                cond=cond,
                timesteps=timesteps,
                args=args,
                tv=tv,
                device=device,
                log_writer=log_writer,
            )

        log_data.loss_log_step_cd.append(
            loss_1d[cd_mask].mean().detach().item() if cd_mask.any() else 0
        )
        log_data.loss_log_step_non_cd.append(
            loss_1d[~cd_mask].mean().detach().item() if (~cd_mask).any() else 0
        )

        for t in timesteps:
            log_data.timestep_coverage[int(t.item())] += 1
            log_data.cumulative_timestep_coverage[int(t.item())] += 1

        return loss_1d

    if args.debug_save_memory_snapshots:
        _dump_memory_snapshot(
            os.path.join(getattr(args, "_snapshot_dir", "."), f"gs{tv.global_step:06d}.pickle")
        )

    def did_step_optimizer_cb():
        _do_post_optimizer_ema_update(model, tv, device=device, args=args)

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


# ---------------------------------------------------------------------------
# Argument parsing & feature-gate validation
# ---------------------------------------------------------------------------

def _add_diffusers_args(parser: argparse.ArgumentParser) -> None:
    """Add generic modern-diffusers arguments on top of the shared ED2 arg parser."""
    parser.add_argument(
        "--model_id", type=str, default=None,
        help="HuggingFace hub model ID or local diffusers directory",
    )
    parser.add_argument(
        "--base", type=str, default=None,
        help="Explicit TrainBaseSpec ID (e.g. 'sana', 'sana-video', 'zimage'). "
             "When omitted, auto-detected from --model_id.",
    )
    parser.add_argument(
        "--trust_remote_code", action="store_true", default=False,
        help="Explicitly allow executing custom_pipeline code for bases that require it.",
    )
    parser.add_argument(
        "--teacher_model_id", type=str, default=None,
        help="HF hub model ID or local path for teacher backbone (if different from --model_id)",
    )
    parser.add_argument(
        "--resume_from", type=str, default=None,
        help="Path to a saved backbone .safetensors checkpoint to resume from",
    )
    parser.add_argument(
        "--save_every", type=int, default=1000,
        help="Save backbone weights every N optimizer steps",
    )
    parser.add_argument(
        "--max_sequence_length", type=int, default=None,
        help="Text encoder token budget (default: spec.default_max_sequence_length)",
    )
    parser.add_argument(
        "--te_quantization", type=str, default="none", choices=list(VALID_QUANT_MODES),
        help="Inference quantization for spec.quantize_infer components (e.g. text encoder). "
             "Bare int8/int4 use bitsandbytes; torchao_int8/int4/fp8 use TorchAO weight-only.",
    )
    parser.add_argument(
        "--backbone_quantization", type=str, default="none", choices=list(VALID_QUANT_MODES),
        help="QLoRA quantization for spec.quantize_trainable backbone (requires --lora).",
    )
    parser.add_argument(
        "--pipeline_max_memory", type=str, default=None,
        help="Explicit memory budget for quantized pipeline placement, forwarded to "
             "from_pretrained(max_memory=...). Bare size sets CPU budget ('40GiB'); "
             "JSON maps devices: '{\"cpu\": \"40GiB\", \"0\": \"15GiB\"}'.",
    )
    parser.add_argument(
        "--training_adapter", type=str, default=None,
        help="HF repo ID or local path to a frozen assistant/de-distillation LoRA "
             "(e.g. ostris/zimage_turbo_training_adapter); requires --lora.",
    )
    parser.add_argument(
        "--flow_shift", type=float, default=None,
        help="Training flow-matching shift override (default: spec.default_flow_shift).",
    )
    parser.add_argument(
        "--latent_sample", type=str, default=None, choices=["sample", "mode"],
        help="VAE posterior draw override (default: spec.default_latent_sample).",
    )
    parser.add_argument(
        "--latent_norm", type=str, default=None,
        help="VAE latent normalization override (default: spec.latent_norm_kind; e.g. 'none').",
    )
    parser.add_argument(
        "--vae_dtype", type=str, default=None, choices=["bf16", "fp32"],
        help="Optional VAE dtype override (e.g. 'fp32' for true-fp32 Wan VAE reload).",
    )

    # Video training arguments
    parser.add_argument("--is_video", action="store_true", help="Enable video training mode")
    parser.add_argument("--video_frames", type=int, default=81, help="Number of frames to extract per video")
    parser.add_argument("--video_fps", type=int, default=16, help="Target FPS for the video")
    parser.add_argument("--default_motion_score", type=int, default=30, help="Default motion score appended to captions")

    # DPO arguments
    parser.add_argument("--dpo_beta", type=float, default=0.1, help="DPO temperature/scale factor")
    parser.add_argument("--dpo_signal_clip", type=float, default=10.0, help="Clamp DPO preference signal to [-clip, clip]")
    parser.add_argument(
        "--dpo_reference", type=str, default=None,
        help="Frozen reference for DPO: path to a backbone safetensors file, or 'frozen'.",
    )

    # Diagnostic / comparison-harness arguments
    parser.add_argument("--param_drift_every", type=int, default=0, help="Log trainable parameter norm drift every N steps")
    parser.add_argument("--debug_dump_dir", type=str, default=None, help="Directory for 10-stage tensor dumps")
    parser.add_argument("--fixed_timesteps", type=str, default=None, help="Comma-separated timestep indices (harness parity)")
    parser.add_argument("--dump_sigma_dir", type=str, default=None, help="Directory to persist effective sigma/timestep schedule")
    parser.add_argument("--harness_video_frames", type=str, default="ed", choices=["ed", "official"], help="Video frame selection path")
    parser.add_argument("--harness_noise_seed", type=int, default=None, help="Deterministic noise generator seed (harness only)")
    parser.add_argument("--harness_no_tf32", action="store_true", help="Disable TF32 for cuDNN convs and CUDA matmuls")


def resolve_base_spec(args: Namespace) -> TrainBaseSpec:
    """Resolve the ``TrainBaseSpec`` from ``args.base`` or ``args.model_id``."""
    if not getattr(args, "model_id", None):
        raise ValueError("--model_id is required (pass on CLI or via --config JSON)")
    return detect_base(
        args.model_id,
        explicit_base=getattr(args, "base", None),
        is_video=bool(getattr(args, "is_video", False)),
    )


def validate_diffusers_feature_gates(args: Namespace, spec: TrainBaseSpec) -> None:
    """Fail fast BEFORE loading weights when requested features contradict ``spec.capabilities``."""
    caps = spec.capabilities

    if getattr(args, "lora", False) and not caps.lora_trainable:
        raise ValueError(f"Base {spec.id!r} does not support LoRA training (lora_trainable=False).")

    backbone_q = getattr(args, "backbone_quantization", "none") or "none"
    if backbone_q != "none":
        if not getattr(args, "lora", False):
            raise ValueError(
                "--backbone_quantization requires --lora: QLoRA is the only supported "
                "trainable quantized backbone mode."
            )
        if not caps.quantization_trainable or not spec.quantize_trainable:
            raise ValueError(
                f"Base {spec.id!r} does not support trainable backbone quantization "
                f"(quantization_trainable={caps.quantization_trainable})."
            )

    if getattr(args, "training_adapter", None) and not getattr(args, "lora", False):
        raise ValueError(
            "--training_adapter requires --lora: the frozen assistant/de-distillation LoRA "
            "must be paired with a trainable 'default' LoRA adapter."
        )

    if getattr(args, "self_flow_p", 0) and args.self_flow_p > 0 and not caps.self_flow_ok:
        raise ValueError(f"Base {spec.id!r} does not support Self-Flow (self_flow_ok=False).")

    if getattr(args, "dpo_p", 0) and args.dpo_p > 0 and not caps.dpo_ok:
        raise ValueError(f"Base {spec.id!r} does not support DPO (dpo_ok=False).")

    if getattr(args, "teacher", None) and len(args.teacher) > 0 and not caps.teacher_distill_ok:
        raise ValueError(f"Base {spec.id!r} does not support teacher distillation (teacher_distill_ok=False).")

    te_q = getattr(args, "te_quantization", "none") or "none"
    if te_q != "none" and (not caps.quantization_infer or not spec.quantize_infer):
        raise ValueError(
            f"Base {spec.id!r} does not support inference component quantization "
            f"(quantization_infer={caps.quantization_infer}, quantize_infer={spec.quantize_infer})."
        )

    if getattr(args, "is_video", False) and not spec.is_video:
        raise ValueError(
            f"--is_video was set, but resolved base {spec.id!r} is an image base (is_video=False)."
        )

    if not caps.te_trainable:
        args.disable_textenc_training = True


def _setup_diffusers_args(args: Namespace) -> tuple[Namespace, TrainBaseSpec]:
    """Resolve spec, validate feature gates, and fill in derived fields."""
    spec = resolve_base_spec(args)
    validate_diffusers_feature_gates(args, spec)

    if getattr(args, "max_sequence_length", None) is None:
        args.max_sequence_length = spec.default_max_sequence_length
    if getattr(args, "flow_shift", None) is None:
        args.flow_shift = spec.default_flow_shift
    if getattr(args, "latent_sample", None) is None:
        args.latent_sample = spec.default_latent_sample
    if getattr(args, "latent_norm", None) is None:
        args.latent_norm = spec.latent_norm_kind

    # Mirror generic overrides to the attribute names read by load_diffusers_model()
    if getattr(args, "sana_flow_shift", None) is None:
        args.sana_flow_shift = args.flow_shift
    if getattr(args, "vae_dtype", None) is not None:
        args.sana_video_vae_dtype = args.vae_dtype
    elif not hasattr(args, "sana_video_vae_dtype"):
        args.sana_video_vae_dtype = "bf16"

    if args.resume_from is None:
        args.resume_from = args.resume_ckpt
    if args.resume_from == "findlast":
        args.resume_from = find_last_checkpoint(args.logdir, resolve_to_transformer=True, spec=spec)
    if args.resume_ckpt is None or args.resume_ckpt == "findlast":
        args.resume_ckpt = args.resume_from
    if args.lora_resume == "findlast":
        args.lora_resume = find_last_lora(args.logdir, spec=spec)

    if not hasattr(args, "sample_every"):
        args.sample_every = args.sample_steps

    if not isinstance(args.resolution, list):
        args.resolution = [args.resolution]
    if spec.is_video:
        if len(args.resolution) > 1:
            raise ValueError("Video training requires a single --resolution value")
        if args.resolution_multiplier and len(args.resolution_multiplier) > 1:
            raise ValueError("Video training requires a single resolution_multiplier value")

    fixed_ts = getattr(args, "fixed_timesteps", None)
    if isinstance(fixed_ts, str):
        args.fixed_timesteps = _parse_fixed_timesteps(fixed_ts, "--fixed_timesteps")

    batch_size = args.batch_size
    optimizer_batch_size = args.optimizer_batch_size
    if args.initial_batch_size is None:
        args.initial_batch_size = optimizer_batch_size if optimizer_batch_size is not None else batch_size
    if args.final_batch_size is None:
        args.final_batch_size = optimizer_batch_size if optimizer_batch_size is not None else batch_size

    if args.resolution_multiplier and len(args.resolution_multiplier) != len(args.resolution):
        raise ValueError(
            f"--resolution_multiplier: pass one multiplier per --resolution entry "
            f"(got {len(args.resolution_multiplier)} for {len(args.resolution)} resolutions)"
        )

    args.forward_slice_size = _expand_to_per_resolution(
        args.forward_slice_size, args.resolution, "forward_slice_size"
    )
    args.max_backward_slice_size = _expand_to_per_resolution(
        args.max_backward_slice_size, args.resolution, "max_backward_slice_size"
    )

    if args.caption_cross_concatenation_p > 0:
        raise ValueError(f"--caption_cross_concatenation_p > 0 is not supported for {spec.id} training")

    if getattr(args, "dpo_p", 0) > 0:
        if not getattr(args, "ema_device", None) or args.ema_device == "cpu":
            logging.info("DPO enabled: force-enabling EMA as reference model")
            args.ema_device = "cuda"
        if not getattr(args, "ema_decay_rate", None):
            args.ema_decay_rate = 0.9999

    dpo_ref = getattr(args, "dpo_reference", None)
    if dpo_ref is not None and dpo_ref != "frozen" and not os.path.isfile(dpo_ref):
        raise ValueError(
            f"--dpo_reference must be 'frozen' or a path to an existing backbone safetensors file "
            f"(got: {dpo_ref!r})"
        )

    return args, spec


def parse_diffusers_args() -> tuple[Namespace, TrainBaseSpec]:
    """Parse CLI / JSON config args for generic diffusers training."""
    args = parse_train_args(
        description="Train modern diffusers models with EveryDream2 infrastructure",
        extra_args_fn=_add_diffusers_args,
        require_resume_ckpt=False,
    )
    return _setup_diffusers_args(args)


def _parse_fixed_timesteps(raw: str, flag_name: str) -> list[int]:
    try:
        parsed = [int(tok) for tok in raw.split(",") if tok.strip() != ""]
    except ValueError as exc:
        raise ValueError(f"{flag_name} must be comma-separated ints, got {raw!r}") from exc
    if not parsed:
        raise ValueError(f"{flag_name} is set but contains no indices")
    if min(parsed) < 0:
        raise ValueError(f"{flag_name} indices must be >= 0")
    return parsed


def _expand_to_per_resolution(values: list, resolutions: list, name: str) -> list:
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


# ---------------------------------------------------------------------------
# Model setup, EMA, and device placement
# ---------------------------------------------------------------------------

def _load_and_prepare_model(
    args: Namespace,
    spec: TrainBaseSpec,
    device: torch.device,
    log_folder: str,
) -> DiffusersTrainingModel:
    logging.info(f"Loading {spec.id} model from {args.model_id}...")
    if args.debug_no_load_model:
        logging.warning("--debug_no_load_model passed - not loading model!")
        return DiffusersTrainingModel(
            spec=spec,
            noise_scheduler=None,
            text_encoder=None,
            tokenizer=None,
            backbone=None,
            vae=None,
            model_id=args.model_id,
        )

    model = load_diffusers_model(args, spec)
    _maybe_dump_sigma_schedule(args, model.noise_scheduler)

    if get_use_ema_decay_training(args):
        _init_diffusers_ema(model, args, device, log_folder)
    else:
        model.backbone_ema = None
        model.ema_working_dir = None
        model.lora_ema = None

    dpo_ref = getattr(args, "dpo_reference", None)
    if dpo_ref is not None:
        _setup_dpo_reference(model, dpo_ref, device)

    _move_model_to_device(model, args, device)

    # QLoRA safety: k-bit backbones already have gradient checkpointing enabled by
    # load_diffusers_model(); do not call enable_gradient_checkpointing() again.
    if args.gradient_checkpointing and not getattr(model, "is_kbit_prepared", False):
        backbone = getattr(model, spec.backbone_attr)
        backbone.enable_gradient_checkpointing()

    return model


def _init_diffusers_ema(
    model: DiffusersTrainingModel,
    args: Namespace,
    device: torch.device,
    log_folder: str,
) -> None:
    """Initialise (or resume) EMA shadow weights for ``model.backbone``.

    QLoRA safety: when ``args.lora`` is True (required for QLoRA), always takes
    ``init_lora_ema`` and NEVER calls ``copy.deepcopy(model.backbone)``.
    """
    if args.lora:
        init_lora_ema(model, args, device, args.lora_resume or "")
        return

    backbone = getattr(model, model.spec.backbone_attr)
    resume_dir = os.path.dirname(args.resume_from) if args.resume_from else ""

    if args.ema_device == "disk":
        ema_wd = os.path.join(log_folder, "ema_working")
        os.makedirs(ema_wd, exist_ok=True)
        model.ema_working_dir = ema_wd

        working_file = os.path.join(ema_wd, "transformer_ema.safetensors")
        resume_file = os.path.join(resume_dir, "transformer_ema.safetensors")
        if not os.path.isfile(working_file):
            if os.path.isfile(resume_file):
                logging.info(f"EMA (disk): resuming backbone EMA from sidecar {resume_file}")
                shutil.copy2(resume_file, working_file)
            else:
                logging.info(f"EMA (disk): initialising backbone EMA from current weights -> {working_file}")
                state = {k: v.detach().cpu().contiguous() for k, v in backbone.state_dict().items()}
                safetensors.torch.save_file(state, working_file)
        else:
            logging.info(f"EMA (disk): found existing working file {working_file}")
        return

    if model.backbone_ema is None:
        ema = copy.deepcopy(backbone).to(args.ema_device, dtype=backbone.dtype)
        ema.requires_grad_(False)
        model.backbone_ema = ema
    else:
        model.backbone_ema = model.backbone_ema.to(args.ema_device, dtype=backbone.dtype)
        model.backbone_ema.requires_grad_(False)

    if resume_dir:
        resume_file = os.path.join(resume_dir, "transformer_ema.safetensors")
        if os.path.isfile(resume_file):
            logging.info(f"EMA: loading backbone EMA sidecar from {resume_file}")
            sd = safetensors.torch.load_file(resume_file, device=args.ema_device)
            missing, unexpected = model.backbone_ema.load_state_dict(sd, strict=False)
            if missing:
                logging.warning(f"EMA resume: backbone missing keys (first 5): {missing[:5]}")
            if unexpected:
                logging.warning(f"EMA resume: backbone unexpected keys (first 5): {unexpected[:5]}")


def _setup_dpo_reference(model: DiffusersTrainingModel, dpo_ref: str, device: torch.device) -> None:
    backbone = getattr(model, model.spec.backbone_attr)
    logging.info(f"DPO: setting up frozen reference from {dpo_ref!r}")
    ref = copy.deepcopy(backbone)
    if dpo_ref != "frozen":
        sd = safetensors.torch.load_file(dpo_ref, device="cpu")
        missing, unexpected = ref.load_state_dict(sd, strict=False)
        if missing:
            logging.warning(f"DPO ref load: missing keys (first 5): {missing[:5]}")
        if unexpected:
            logging.warning(f"DPO ref load: unexpected keys (first 5): {unexpected[:5]}")
        del sd
    ref = ref.to(device, dtype=backbone.dtype)
    ref.requires_grad_(False)
    ref.eval()
    model.dpo_reference_backbone = ref
    logging.info("DPO: frozen reference ready")


def _move_model_to_device(model: DiffusersTrainingModel, args: Namespace, device: torch.device) -> None:
    backbone = getattr(model, model.spec.backbone_attr)
    if not _is_dispatched(backbone):
        backbone.to(device)
    if model.self_flow_proj_head is not None:
        model.self_flow_proj_head.to(device)
    if model.teacher_backbone is not None:
        model.teacher_backbone.to(device)
    if model.backbone_ema is not None:
        model.backbone_ema.to(device)
    if not args.offload_text_encoder and not _is_dispatched(model.text_encoder):
        model.text_encoder.to(device)
    if not args.offload_vae and not _is_dispatched(model.vae):
        model.vae.to(device)


def _do_post_optimizer_ema_update(
    model: DiffusersTrainingModel,
    tv: TrainingVariables,
    device: torch.device,
    args: Namespace,
) -> None:
    if not get_use_ema_decay_training(args):
        return
    samples_since_ema = tv.total_trained_samples_count - tv.last_ema_total_trained_samples_count
    steps_since_ema = samples_since_ema / args.batch_size
    if steps_since_ema <= args.ema_update_interval:
        return
    effective_ema_decay_rate = args.ema_decay_rate ** samples_since_ema
    backbone = getattr(model, model.spec.backbone_attr)
    if model.lora_ema is not None:
        for comp, ema_state in model.lora_ema.items():
            update_lora_ema(
                getattr(model, comp),
                ema_state,
                effective_ema_decay_rate,
                default_device=device,
                ema_device=args.ema_device,
            )
    elif model.ema_working_dir is not None:
        ema_file = os.path.join(model.ema_working_dir, "transformer_ema.safetensors")
        update_ema_disk(backbone, ema_file, effective_ema_decay_rate)
    else:
        update_ema(
            backbone,
            model.backbone_ema,
            effective_ema_decay_rate,
            default_device=device,
            ema_device=args.ema_device,
        )
    tv.last_ema_total_trained_samples_count = tv.total_trained_samples_count


# ---------------------------------------------------------------------------
# Data loading & validation
# ---------------------------------------------------------------------------

def setup_diffusers_training_variables(args: Namespace) -> TrainingVariables:
    tv = TrainingVariables()
    tv.setup_default_slice_sizes(args)
    return tv


def _resolve_diffusers_source_items(args: Namespace, spec: TrainBaseSpec) -> list:
    aspects_per_resolution = {r: aspects_module.get_aspect_buckets(r) for r in args.resolution}
    return resolve_image_source_items(args, aspects_per_resolution, vae_resize_factor=spec.resolution_step)


def _build_diffusers_validator(
    args: Namespace,
    spec: TrainBaseSpec,
    image_source_items: list,
    model: DiffusersTrainingModel,
    log_writer: SummaryWriter,
) -> tuple[EveryDreamValidator | None, list]:
    if args.validation_config is None or args.validation_config == "None":
        return None, image_source_items

    default_val_bs = args.forward_slice_size[0] if args.forward_slice_size else args.batch_size
    validator = EveryDreamValidator(
        args.validation_config,
        default_batch_size=default_val_bs,
        resolution=args.resolution[0],
        log_writer=log_writer,
        approx_epoch_length=sum(i.multiplier for i in image_source_items) / args.batch_size,
        vae_resize_factor=spec.resolution_step,
        default_motion_score=args.default_motion_score if spec.is_video else 30,
    )
    remaining_items = validator.prepare_validation_splits(image_source_items, model=model)
    return validator, remaining_items


def _make_diffusers_validation_callbacks(
    model: DiffusersTrainingModel,
    args: Namespace,
    device: torch.device,
    sample_generator: SampleGenerator,
):
    spec = model.spec
    backbone = getattr(model, spec.backbone_attr)
    val_slice_size = args.forward_slice_size[0] if args.forward_slice_size else args.batch_size
    latent_norm_override = getattr(args, "latent_norm", None)
    latent_sample_override = getattr(args, "latent_sample", None)

    def get_conditioning(captions: list[str], _batch: dict) -> ConditioningBatch:
        model.load_textenc_to_device(device)
        with torch.no_grad():
            cond = repeat_with_oom_handling(
                initial_slice_size=val_slice_size,
                callback=lambda sz: encode_conditioning(model, captions, device, slice_size=sz),
                oom_log_info=f"OOM {spec.id} validation text encode",
            )
        if args.offload_text_encoder:
            model.load_textenc_to_device("cpu")
        return cond

    def get_prediction_and_target(image: torch.Tensor, conditioning: ConditioningBatch) -> ValidationStepResult:
        batch_size = image.shape[0]
        timesteps = get_uniform_timesteps(
            batch_size=batch_size,
            batch_share_timesteps=False,
            device=device,
            timesteps_ranges=[(args.timestep_start, args.timestep_end)] * batch_size,
        )
        if spec.capabilities.flow_matching:
            timesteps = TrainFlowMatchEulerDiscreteScheduler.get_shifted_timesteps(
                timesteps, model.noise_scheduler.timesteps
            ).to(device)

        model.load_vae_to_device(device)
        latents = repeat_with_oom_handling(
            initial_slice_size=val_slice_size,
            callback=lambda sz: encode_latents(
                model,
                image,
                device,
                slice_size=sz,
                latent_norm_override=latent_norm_override,
                latent_sample_override=latent_sample_override,
            ),
            oom_log_info=f"OOM {spec.id} validation VAE encode",
        )
        if args.offload_vae:
            model.load_vae_to_device("cpu")

        noise = torch.randn_like(latents)
        noisy_latents = model.noise_scheduler.add_noise(latents, noise, timesteps)

        _, model_pred, target = repeat_with_oom_handling(
            initial_slice_size=val_slice_size,
            callback=lambda sz: compute_diffusers_loss(
                backbone=backbone,
                noise_scheduler=model.noise_scheduler,
                z=latents,
                cond=conditioning,
                timesteps=timesteps,
                spec=spec,
                noise=noise,
                slice_size=sz,
            ),
            oom_log_info=f"OOM {spec.id} validation backbone forward",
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


def _run_diffusers_validation(
    validator: EveryDreamValidator,
    model: DiffusersTrainingModel,
    global_step: int,
    args: Namespace,
    device: torch.device,
    sample_generator: SampleGenerator,
    context_label: str,
) -> None:
    get_conditioning, get_prediction_and_target, make_inference_pipe = _make_diffusers_validation_callbacks(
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


def build_diffusers_data_loader(
    args: Namespace,
    spec: TrainBaseSpec,
    seed: int,
    plugin_runner: PluginRunner,
    image_source_items: list | None = None,
):
    from data.data_loader import DataLoaderMultiAspect
    from data.every_dream import EveryDreamBatch, build_torch_dataloader

    global_resolution_weights = {
        r: (args.resolution_multiplier[i] if args.resolution_multiplier else 1.0)
        for i, r in enumerate(args.resolution)
    }
    if any(w != 1.0 for w in global_resolution_weights.values()):
        logging.info(f"{spec.id} data: resolution weights: {global_resolution_weights}")

    if image_source_items is None:
        image_source_items = _resolve_diffusers_source_items(args, spec)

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
        default_motion_score=args.default_motion_score if spec.is_video else 30,
        load_dpo_bad=getattr(args, "load_dpo_bad", False),
        rotation_degrees=getattr(args, "rotation_degrees", 0.0),
    )

    data_loader = build_torch_dataloader(
        dataset,
        batch_size=args.batch_size,
        num_workers=args.num_dataloader_workers if args.num_dataloader_workers is not None else 4,
    )

    if spec.is_video:
        from data.video_train_item import set_debug_video_path
        set_debug_video_path(os.path.join(args.logdir, "debug_video_frames"))

    return dataset, data_loader


# ---------------------------------------------------------------------------
# Step & diagnostic helpers
# ---------------------------------------------------------------------------

def _draw_training_noise(clean_latents: torch.Tensor, args: Namespace, log_data: LogData) -> torch.Tensor:
    harness_noise_seed = getattr(args, "harness_noise_seed", None)
    if harness_noise_seed is None:
        harness_noise_seed = getattr(args, "sana_harness_noise_seed", None)
    if harness_noise_seed is not None:
        gen = torch.Generator(device=clean_latents.device).manual_seed(int(harness_noise_seed))
        noise_full = torch.randn(
            clean_latents.shape, generator=gen, dtype=clean_latents.dtype, device=clean_latents.device
        )
    else:
        noise_full = torch.randn_like(clean_latents)

    if args.noise_hungarian_match:
        perm = do_hungarian_noise_permutation(clean_latents, noise_full, args.noise_hungarian_pool_size)
        raw_error, opt_error = matched_noise_errors(clean_latents, noise_full, perm)
        log_data.extra_data["hungarian_error_sum_raw"] += raw_error
        log_data.extra_data["hungarian_error_sum_opt"] += opt_error
        noise_full = noise_full[perm]

    stage_dump.dump_stage(
        noise_full,
        Stage.NOISE,
        extra={"hungarian_matched": bool(args.noise_hungarian_match), "harness_seed": harness_noise_seed},
    )
    return noise_full


def _sample_cond_dropout_mask(nibble: dict, n: int, default_p: float, device: torch.device) -> torch.Tensor:
    cd_mask = torch.zeros(n, dtype=torch.bool, device=device)
    per_item = nibble.get("cond_dropout", [None] * n)
    for i in range(n):
        p = per_item[i] if per_item[i] is not None else default_p
        cd_mask[i] = random.random() < p
    return cd_mask


def _compute_step_self_flow_loss(
    model: DiffusersTrainingModel,
    backbone: torch.nn.Module,
    clean_latents: torch.Tensor,
    noise: torch.Tensor,
    cond: ConditioningBatch,
    timesteps: torch.Tensor,
    args: Namespace,
    tv: TrainingVariables,
    device: torch.device,
    log_writer: SummaryWriter | None,
) -> torch.Tensor:
    spec = model.spec
    forward_fn = _forward_fn_for(spec)
    n = clean_latents.shape[0]
    num_train_timesteps = model.noise_scheduler.config.num_train_timesteps
    s_timesteps = torch.randint(0, num_train_timesteps, (n,), device=device)
    if spec.capabilities.flow_matching:
        s_timesteps = TrainFlowMatchEulerDiscreteScheduler.get_shifted_timesteps(
            s_timesteps, model.noise_scheduler.timesteps
        )
    patch_size = getattr(backbone.config, "patch_size", 1)

    x_tau, x_tau_min, tau_min_ts, tau_1d, tau_mask_1d = build_self_flow_latents(
        latents=clean_latents,
        noise=noise,
        noise_scheduler=model.noise_scheduler,
        t=timesteps,
        s=s_timesteps,
        mask_ratio=args.self_flow_mask_ratio,
        patch_size=patch_size,
    )

    sf_student_mod, sf_teacher_mod = get_self_flow_modules(backbone, model.backbone_ema, args.self_flow_mode)

    student_storage = {}
    def _sf_student_hook(_module, _inp, output):
        student_storage["h"] = output[0] if isinstance(output, tuple) else output
    student_handle = sf_student_mod.register_forward_hook(_sf_student_hook)
    try:
        forward_fn(backbone, x_tau.to(dtype=cond.embeds.dtype), cond, tau_1d.to(dtype=cond.embeds.dtype))
    finally:
        student_handle.remove()

    teacher_storage = {}
    def _sf_teacher_hook(_module, _inp, output):
        teacher_storage["h"] = output[0] if isinstance(output, tuple) else output
    teacher_handle = sf_teacher_mod.register_forward_hook(_sf_teacher_hook)
    try:
        with torch.no_grad():
            forward_fn(model.backbone_ema, x_tau_min.to(dtype=cond.embeds.dtype), cond, tau_min_ts.to(dtype=cond.embeds.dtype))
    finally:
        teacher_handle.remove()

    l_rep_1d = compute_self_flow_loss(
        student_features=student_storage["h"],
        teacher_features=teacher_storage["h"],
        proj_head=model.self_flow_proj_head,
        debug_mask=tau_mask_1d,
    )
    if log_writer is not None and (tv.global_step + 1) % args.log_step == 0:
        log_writer.add_scalar("loss/self_flow", l_rep_1d.mean().item(), global_step=tv.global_step)
    return args.self_flow_gamma * l_rep_1d


def _draw_stratified_timesteps(
    batch_size: int,
    tv: TrainingVariables,
    model,
    args: Namespace,
    device: torch.device,
) -> torch.Tensor:
    """Return a (batch_size,) tensor of training timesteps."""
    fixed = getattr(args, "fixed_timesteps", None)
    if fixed is None:
        fixed = getattr(args, "sana_fixed_timesteps", None)
    if fixed:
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

    spec = getattr(model, "spec", None)
    if spec is None or spec.capabilities.flow_matching:
        return TrainFlowMatchEulerDiscreteScheduler.get_shifted_timesteps(
            timestep_indices, model.noise_scheduler.timesteps
        ).to(device)
    return timestep_indices.to(device)


@torch.no_grad()
def _record_param_drift(model, global_step: int, log_writer, logdir) -> dict:
    """Aggregate stats of trainable backbone tensors -> TensorBoard + param_drift.csv."""
    spec = getattr(model, "spec", None)
    backbone = getattr(model, spec.backbone_attr) if spec is not None else model.backbone
    trainable = [p for p in backbone.parameters() if p.requires_grad]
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
    dump_dir = getattr(args, "dump_sigma_dir", None) or getattr(args, "sana_dump_dir", None)
    if not dump_dir:
        return
    os.makedirs(dump_dir, exist_ok=True)
    sigmas = noise_scheduler.sigmas.float()
    timesteps = noise_scheduler.timesteps.float()
    out_path = os.path.join(dump_dir, "sigma_schedule.npz")
    np.savez(
        out_path,
        sigmas=sigmas.numpy(),
        timesteps=timesteps.numpy(),
        shift=float(noise_scheduler.shift),
    )
    qs = torch.quantile(sigmas, torch.tensor([0.0, 0.25, 0.5, 0.75, 1.0]))
    logging.info(
        f" * [sigma dump] sigma schedule (shift={noise_scheduler.shift:.4f}): "
        f"min={qs[0]:.4f} q25={qs[1]:.4f} med={qs[2]:.4f} q75={qs[3]:.4f} max={qs[4]:.4f} -> {out_path}"
    )


def _update_tv_for_batch(tv: TrainingVariables, full_batch: dict, args: Namespace) -> None:
    if full_batch["image"].ndim == 5:
        image_pixel_count = full_batch["image"].shape[-2] * full_batch["image"].shape[-1]
    else:
        image_pixel_count = full_batch["image"].shape[2] * full_batch["image"].shape[3]
    tv.batch_resolution = get_best_match_resolution(args.resolution, image_pixel_count)
    tv.forward_slice_size = tv.default_forward_slice_size[tv.batch_resolution]
    tv.max_backward_slice_size = tv.default_max_backward_slice_size[tv.batch_resolution]


def _is_first_step_of_save_epoch(epoch: int, local_step: int, args: Namespace) -> bool:
    every_n_epochs = args.save_every_n_epochs
    if every_n_epochs is None or every_n_epochs < 1:
        return False
    return (
        epoch > 0
        and epoch % every_n_epochs == 0
        and local_step == 0
        and args.save_ckpts_from_n_epochs <= epoch < args.max_epochs
    )


def _make_ckpt_path(logdir: str, args: Namespace, epoch: int, tv: TrainingVariables) -> str:
    return os.path.join(
        logdir,
        "ckpts",
        f"{args.project_name}-ep{epoch:02}-gs{tv.global_step:05}-n{tv.total_trained_samples_count:06}",
    )


def _apply_harness_startup_hooks(args: Namespace) -> None:
    if getattr(args, "debug_dump_dir", None):
        stage_dump.set_dump_dir(os.path.join(args.debug_dump_dir, "ours"))

    frames_mode = getattr(args, "harness_video_frames", None) or getattr(args, "sana_harness_video_frames", "ed")
    if frames_mode == "official":
        from data import video_train_item
        video_train_item.set_harness_frames_mode("official")
        logging.info(
            " * [harness] video frames path = OFFICIAL parity "
            "(first-N consecutive frames, float bilinear fill-crop)"
        )

    if getattr(args, "harness_no_tf32", False) or getattr(args, "sana_harness_no_tf32", False):
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cuda.matmul.allow_tf32 = False
        logging.info(" * [harness] TF32 disabled (cudnn convs + cuda matmuls)")


def _select_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _init_gpu_monitor(device: torch.device):
    try:
        from utils.gpu import GPU
        gpu_device = device if device.index is not None else torch.device(device.type, 0)
        gpu = GPU(gpu_device) if device.type == "cuda" else None
        if device.type == "cuda":
            torch.cuda.memory._set_allocator_settings("expandable_segments:True")
        return gpu
    except Exception:
        return None


def _load_optimizer_config(path: str) -> dict:
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Optimizer config not found: {path}. "
            "Pass --optimizer_config pointing to a valid JSON file (e.g. optimizer.json)."
        )
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _build_plugin_runner(args: Namespace, model: DiffusersTrainingModel, optimizer_config: dict) -> PluginRunner:
    if args.plugins is not None:
        plugins = [load_plugin(name) for name in args.plugins]
    else:
        logging.info("No plugins specified")
        plugins = []
    plugin_runner = PluginRunner(plugins=plugins)
    plugin_runner.run_on_model_load(
        unet=model.unet,
        text_encoder=model.text_encoder,
        tokenizer=model.tokenizer,
        optimizer_config=optimizer_config,
    )
    return plugin_runner


if __name__ == "__main__":
    main_diffusers()
