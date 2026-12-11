"""
Shared sample generation for SD/SDXL (train.py) and modern diffusers bases
(train_sana.py / train_diffusers.py).

Extracts the common logic that was duplicated in both training scripts into a
single function, implementing DRY / SRP.

Dispatch is spec-driven (bd EveryDream2trainer-s6t.4): a model carrying a
``TrainBaseSpec`` (``model.spec``) resolves its backbone via
``spec.backbone_attr`` and gets the modern sampling flow (inference pipes
built without the SD-only flow-match-shift kwargs, best-effort VAE tiling per
``spec.default_vae_tiling``, and the frozen ``--training_adapter`` disabled
for every sampling pass). Models without a spec (legacy train.py
TrainingModel) keep the historical SD/SDXL behavior untouched — the attribute
sniffing this used to do is gone entirely.
"""
import contextlib
import gc
import logging
import os
import shutil

import torch

from core.lora import lora_ema_inplace_swap
from model.training_model import get_use_ema_decay_training
from utils.inference_context import inference_guard
from utils.isolate_rng import isolate_rng
from utils.model_offload import unload_model_for_pause, reload_model_for_resume


def _unwrap(m):
    return m.module if isinstance(m, torch.nn.parallel.DistributedDataParallel) else m


def _training_adapter_guard(model):
    """Context that deactivates a frozen --training_adapter assistant LoRA.

    Distilled turbo models must sample at their native turbo steps/CFG, and
    the install for an external-gen server must capture the same. No-op for
    models without the concept (legacy TrainingModel, or a modern run with no
    training adapter — :meth:`disable_training_adapter` no-ops itself)."""
    if hasattr(model, "disable_training_adapter"):
        return model.disable_training_adapter()
    return contextlib.nullcontext()


@contextlib.contextmanager
def _spec_vae_tiling(pipe, spec):
    """Best-effort temporary VAE tiling for modern bases, gated by
    ``spec.default_vae_tiling`` (previous state restored after generation).
    Legacy (spec=None) never tiles on these paths — exactly the old SANA-only
    behavior, minus the sniffing."""
    vae = getattr(pipe, 'vae', None) if pipe is not None else None
    was = getattr(vae, 'use_tiling', None)
    enable = (spec is not None and spec.default_vae_tiling and was is not None)
    if enable:
        vae.enable_tiling()
    try:
        yield
    finally:
        if enable:
            if was:
                vae.enable_tiling()
            else:
                vae.disable_tiling()


@contextlib.contextmanager
def _any_vae_tiling(pipe, spec):
    """LoRA-EMA pass: the historical code tiled whenever the VAE supported it
    for BOTH families. Keep that for legacy; modern bases additionally honor
    ``spec.default_vae_tiling``."""
    vae = getattr(pipe, 'vae', None) if pipe is not None else None
    was = getattr(vae, 'use_tiling', None)
    enable = was is not None and (spec.default_vae_tiling if spec is not None else True)
    if enable:
        vae.enable_tiling()
    try:
        yield
    finally:
        if enable:
            if was:
                vae.enable_tiling()
            else:
                vae.disable_tiling()


def _guard_modules(model, spec):
    """Modules whose eval/no-grad state inference_guard flips during sampling."""
    if spec is not None:
        guards = [getattr(model, spec.backbone_attr)]
        if spec.capabilities.te_trainable:
            te = getattr(model, "text_encoder", None)
            if te is not None:
                guards.append(te)
            te2 = getattr(model, "text_encoder_2", None)
            if te2 is not None:
                guards.append(te2)
        return guards
    guards = [model.unet, model.text_encoder]
    if model.text_encoder_2:
        guards.append(model.text_encoder_2)
    return guards


def generate_samples(
    model,
    sample_generator,
    global_step: int,
    batch: dict | None,
    args,
    device,
    log_folder: str,
    log_time: str | None,
    train_dtype,
    vae_dtype,
    swap_ema_requested: bool = False,
) -> None:
    if getattr(sample_generator, "disabled", False):
        # --sample_prompts "" — sampling is off for this run (bd at0).
        return
    with isolate_rng():
        sample_generator.reload_config()
        if batch is not None:
            flattened_captions_dict = [
                v for _, l in batch["captions"].items() for v in l
            ]
            sample_generator.update_random_captions(flattened_captions_dict)

        torch.cuda.empty_cache()

        spec = getattr(model, 'spec', None)

        # ── Modern (spec) vs legacy (SD/SDXL) pipe-building profiles ─────
        # The modern profile carries no flow_match_shift kwargs (the spec's
        # pipeline + inference scheduler own the shift) and is never bulk
        # .to(device)-moved (quantized/dispatched components cannot move).
        def _pipe_kwargs():
            if spec is not None:
                return {}
            return dict(flow_match_shift=args.flow_match_shift,
                        flow_match_shift_dynamic=args.flow_match_shift_dynamic)

        def _project_name():
            if spec is not None:
                return args.project_name or getattr(model, 'model_id', 'diffusers-model')
            return args.project_name

        def _build_pipe(use_ema: bool = False):
            pipe = sample_generator.create_inference_pipe(
                model_being_trained=model,
                diffusers_scheduler_config=model.noise_scheduler.config,
                use_ema=use_ema,
                **_pipe_kwargs(),
            )
            if spec is None:
                pipe = pipe.to(device)
            return pipe

        def _sample(pipe, subdir: str):
            """One generate pass with VAE-tiling handled per spec (modern) or
            not at all (legacy), under a disabled training adapter."""
            with _training_adapter_guard(model), _spec_vae_tiling(pipe, spec):
                sample_generator.generate_samples(
                    pipe, global_step,
                    extra_info="", samples_subdir=subdir,
                    project_name=_project_name(),
                    log_time=log_time,
                    external_model_key=external_model_key,
                    external_model_save_path=external_model_save_path,
                )

        # ── External-gen setup ──────────────────────────────────────────
        needs_external = (
            sample_generator.external_batch_requests
            and sample_generator.external_gen_enabled
            and sample_generator.external_gen_base_url
        )

        external_model_key = None
        external_model_save_path = None
        if needs_external:
            with _training_adapter_guard(model):
                inference_pipe = _build_pipe()
                external_model_save_path = (
                    sample_generator.external_gen_model_save_dir
                    or f"{log_folder}/external_samplegen_model/gs{global_step:05}"
                )

                from utils.external_image_generator import install_model
                ext_project_name = args.project_name or getattr(model, 'model_id', 'model')
                external_model_key = install_model(
                    sample_generator.external_gen_base_url,
                    external_model_save_path,
                    model_name=f"{ext_project_name}-gs{global_step:05}",
                    pipeline=inference_pipe,
                )
                del inference_pipe
                torch.cuda.empty_cache()

        do_offload = needs_external and sample_generator.offload_model_for_external_gen
        if do_offload:
            unload_model_for_pause(model)
            gc.collect()
            torch.cuda.empty_cache()

        # ── Determine passes ────────────────────────────────────────────
        ema_active = get_use_ema_decay_training(args)
        run_nonema = args.ema_sample_nonema_model
        run_ema = args.ema_sample_ema_model
        if swap_ema_requested:
            run_nonema = not run_nonema
            run_ema = not run_ema
        run_nonema = run_nonema or not ema_active
        run_ema = run_ema and ema_active

        guard_modules = _guard_modules(model, spec)

        with inference_guard(*guard_modules):
            # ── Non-EMA (live model) pass ──
            if run_nonema and not needs_external:
                logging.info(f" * Generating samples [non-EMA model] at gs:{global_step}")
                pipe = _build_pipe()
                _sample(pipe, "samples")
                del pipe
                torch.cuda.empty_cache()

            # ── EMA pass ──
            if run_ema and not needs_external:
                logging.info(f" * Generating samples [EMA model] at gs:{global_step}")

                if model.lora_ema is not None:
                    # ── Adapter-params-only EMA (LoRA): swap adapter weights ──
                    logging.info(" * Generating samples [EMA LoRA] ...")
                    with lora_ema_inplace_swap(model):
                        pipe = _build_pipe(use_ema=False)  # live modules now carry EMA adapter weights
                        # Historical behavior: this pass tiles whenever the VAE
                        # supports it (legacy included), gated by the spec for
                        # modern bases.
                        with _training_adapter_guard(model), _any_vae_tiling(pipe, spec):
                            sample_generator.generate_samples(
                                pipe, global_step,
                                extra_info="", samples_subdir="samples-ema",
                                project_name=_project_name(),
                                log_time=log_time,
                                external_model_key=external_model_key,
                                external_model_save_path=external_model_save_path,
                            )
                    del pipe
                    torch.cuda.empty_cache()

                elif spec is not None or model.ema_working_dir is not None:
                    # Disk-offload EMA OR modern in-memory EMA (both sample via
                    # the model's own ema-inference pipeline builder)
                    if model.ema_working_dir is not None:
                        context = model.ema_inplace_swap()
                    else:
                        context = contextlib.nullcontext()

                    with context:
                        pipe = _build_pipe(use_ema=True)
                        _sample(pipe, "samples-ema")
                        del pipe
                    torch.cuda.empty_cache()

                else:
                    # SD/SDXL in-memory EMA
                    _unwrap(model.unet).to("cpu")
                    _unwrap(model.text_encoder).to("cpu")
                    if model.text_encoder_2 is not None:
                        _unwrap(model.text_encoder_2).to("cpu")
                    torch.cuda.empty_cache()
                    try:
                        ema_pipe = sample_generator.create_ema_inference_pipe(
                            model_being_trained=model,
                            diffusers_scheduler_config=model.noise_scheduler.config,
                            flow_match_shift=args.flow_match_shift,
                            flow_match_shift_dynamic=args.flow_match_shift_dynamic,
                        )
                        if ema_pipe is None:
                            logging.warning(
                                " * EMA sampling requested but no EMA weights found yet, "
                                "skipping EMA sample pass"
                            )
                        else:
                            ema_pipe = ema_pipe.to(device)
                            sample_generator.generate_samples(
                                ema_pipe, global_step,
                                extra_info="", samples_subdir="samples-ema",
                                project_name=args.project_name,
                                log_time=log_time,
                                external_model_key=external_model_key,
                                external_model_save_path=external_model_save_path,
                            )
                            del ema_pipe
                    finally:
                        torch.cuda.empty_cache()
                        _unwrap(model.unet).to(device)
                        _unwrap(model.text_encoder).to(device)
                        if model.text_encoder_2 is not None:
                            _unwrap(model.text_encoder_2).to(device)

        # ── External-only pass ──
        if needs_external:
            with inference_guard(*guard_modules), _training_adapter_guard(model):
                sample_generator.generate_samples(
                    pipe=None,
                    global_step=global_step,
                    extra_info="", samples_subdir="samples",
                    project_name=_project_name(),
                    log_time=log_time,
                    external_model_key=external_model_key,
                    external_model_save_path=external_model_save_path,
                )

        # ── Reload model if offloaded ──
        if do_offload:
            reload_model_for_resume(model, device, train_dtype=train_dtype,
                                    vae_dtype=vae_dtype, args=args)

        # ── Cleanup model from server + disk ──
        if needs_external:
            from utils.external_image_generator import unload_model, uninstall_model
            unload_model(sample_generator.external_gen_base_url)
            keep_model = sample_generator.keep_model_after_external_gen
            if not keep_model:
                uninstall_model(sample_generator.external_gen_base_url, external_model_key)
                if os.path.exists(external_model_save_path):
                    shutil.rmtree(external_model_save_path, ignore_errors=True)

        gc.collect()
        torch.cuda.empty_cache()
