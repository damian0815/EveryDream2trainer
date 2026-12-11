#!/usr/bin/env python3
"""Measured QLoRA VRAM probe for spec-driven modern bases (bd s6t.6, 59f).

Answers "how much VRAM does a QLoRA run need on <base> with an 8-bit or 4-bit
transformer" with a measurement instead of a spreadsheet. It drives the REAL
seams — ``load_diffusers_model`` (spec-driven loader + PipelineQuantizationConfig
+ ``prepare_model_for_kbit_training`` + LoRA injection), ``encode_conditioning``
(``spec.conditioning_kind``), ``encode_latents`` (``spec.latent_norm_kind``) and
``compute_diffusers_loss`` (``spec.forward_adapter``) — for one forward/backward
on a synthetic batch, and prints the peak at each stage.

Deliberately NOT a training loop: no optimizer, EMA, nibbles, data loader or
checkpoint saving (that is ``train_diffusers.py``, bd s6t.5). If you find
yourself adding those here, stop and finish s6t.5 instead.

Run it on the GPU box (system python ships the CUDA stack):

    python scripts/qlora_vram_probe.py --base zimage --backbone-quantization int4 \
        --te-quantization int4 --resolution 1024 --rank 16 --steps 3

Output is one ``STAGE name=<stage> alloc=<MiB> peak_alloc=<MiB>
peak_reserved=<MiB>`` line per stage plus a weight census, so the numbers can be
grepped straight out of a log.
"""
from __future__ import annotations

import argparse
import gc
import os
import sys
import time

import torch

# Repo imports (the whole point: measure the shipped code paths). Scripts live one
# level below the repo root, and that root is not on sys.path for `python scripts/x.py`.
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from core.conditioning import encode_conditioning          # noqa: E402
from core.latents import encode_latents                    # noqa: E402
from core.loss_diffusers import compute_diffusers_loss     # noqa: E402
from model.bases import VALID_QUANT_MODES, detect_base, spec_for  # noqa: E402
from model.diffusers_training_model import load_diffusers_model  # noqa: E402


DEFAULT_MODEL_IDS = {
    "zimage": "Tongyi-MAI/Z-Image-Turbo",
    "krea2": "krea/Krea-2-Raw",
}


# ---------------------------------------------------------------------------
# Memory reporting
# ---------------------------------------------------------------------------

def _mib(nbytes: int) -> float:
    return nbytes / (1024 * 1024)


def report(stage: str) -> None:
    """Print current vs peak CUDA memory for *stage* and reset the peak counters
    so the next stage's peak is attributable to that stage."""
    alloc = torch.cuda.memory_allocated()
    peak_alloc = torch.cuda.max_memory_allocated()
    peak_reserved = torch.cuda.max_memory_reserved()
    print(f"STAGE name={stage} alloc={_mib(alloc):.0f} "
          f"peak_alloc={_mib(peak_alloc):.0f} peak_reserved={_mib(peak_reserved):.0f} "
          f"free={_mib(torch.cuda.mem_get_info()[0]):.0f}", flush=True)
    torch.cuda.reset_peak_memory_stats()


def _logical_numel(param: torch.nn.Parameter) -> int:
    """Element count of a parameter *as the model sees it*.

    bitsandbytes reports ``numel()`` over its packed storage (an NF4 weight
    counts half its logical elements, an int8 weight half again vs. fp16), so a
    quantized 6.15B transformer would be censused as 3.09B. The logical shape
    lives on ``quant_state.shape``.
    """
    state = getattr(param, "quant_state", None)
    shape = getattr(state, "shape", None)
    if shape is None:
        return param.numel()
    count = 1
    for dim in shape:
        count *= int(dim)
    return count


def _param_bytes(param: torch.nn.Parameter) -> int:
    """Resident bytes of one parameter, including bitsandbytes' quant_state.

    ``numel() * element_size()`` is wrong for a packed tensor (a 4-bit weight
    reports its logical element count against a uint8 element size), so storage
    is measured directly; bnb keeps its block scales in a side object that is not
    a Parameter and would otherwise go uncounted.
    """
    # NOTE: for TorchAO tensor subclasses (Int8Tensor / Float8Tensor) this returns
    # the LOGICAL pre-quantization size — 2.000 bytes/param on a 6.17B int8 model —
    # because the subclass's own storage reports the original bf16 layout and its
    # component tensors have no readable data_ptr(). Use STAGE after_load minus the
    # other components for the true torchao footprint (bd s6t.7 caveat).
    total = param.untyped_storage().nbytes()
    state = getattr(param, "quant_state", None)
    while state is not None and hasattr(state, "__dict__"):
        for value in vars(state).values():
            if torch.is_tensor(value):
                total += value.numel() * value.element_size()
        state = getattr(state, "state2", None)   # bnb double-quantization
    return total


def census(name: str, module: torch.nn.Module) -> None:
    """Byte-size + storage-class census of one component.

    The storage classes are what prove the QLoRA path actually ran: an
    unquantized backbone shows ``Parameter`` only, while bnb shows
    ``Params4Bit`` / ``Int8Params``. Without this an "int4" number could silently
    be a bf16 number.
    """
    total_bytes, total_numel, classes, devices = 0, 0, {}, set()
    for param in module.parameters():
        total_numel += _logical_numel(param)
        total_bytes += _param_bytes(param)
        classes[type(param).__name__] = classes.get(type(param).__name__, 0) + 1
        devices.add(str(param.device))
    per_param = total_bytes / max(total_numel, 1)
    print(f"WEIGHTS name={name} params={total_numel / 1e9:.2f}B "
          f"bytes={_mib(total_bytes):.0f}MiB bytes_per_param={per_param:.3f} "
          f"storage={classes} devices={sorted(devices)}", flush=True)


# ---------------------------------------------------------------------------
# Probe
# ---------------------------------------------------------------------------

def build_args(cfg) -> argparse.Namespace:
    """Exactly the attributes ``load_diffusers_model`` and
    ``apply_lora_training_config`` read off args.

    Deliberately NOT ``utils.train_args.build_argparser()``: that parser requires
    ``--resume_ckpt`` (it is the SD/SDXL entry point) and drags in the entire
    training CLI, none of which a single-step VRAM probe needs. Listing the
    contract explicitly also means the probe fails loudly if the loader starts
    requiring a new flag, instead of silently probing a different configuration.
    """
    return argparse.Namespace(
        model_id=cfg.model_id,
        resume_from=None,
        # LoRA only: the backbone trains through adapters, the text encoder not at
        # all. disable_unet_training=True would skip creating the adapter entirely.
        lora=True,
        lora_rank=cfg.rank,
        lora_alpha=cfg.rank,
        lora_dropout=0.0,
        lora_resume=None,
        disable_unet_training=False,
        disable_textenc_training=True,
        te_quantization=cfg.te_quantization,
        backbone_quantization=cfg.backbone_quantization,
        pipeline_max_memory=cfg.pipeline_max_memory,
        training_adapter=cfg.training_adapter,
        gradient_checkpointing=not cfg.no_grad_checkpointing,
        trust_remote_code=False,
        max_sequence_length=cfg.max_sequence_length,
        complex_human_instruction=[],
        anchor_reg_alpha=0,
        anchor_reg_cpu_offload=False,
        teacher=None,
        teacher_model_id=None,
        self_flow_p=0,
        is_video=False,
        sana_flow_shift=None,
        sana_video_vae_dtype="bf16",
        # read by model.training_model.get_use_ema_decay_training via the loader
        ema_decay_rate=None,
        ema_strength_target=None,
    )


def probe(cfg) -> None:
    if not torch.cuda.is_available():
        print("ERROR: no CUDA device — this probe measures training VRAM, "
              "run it on the GPU box.", file=sys.stderr)
        raise SystemExit(2)

    spec = spec_for(cfg.base) if cfg.base else detect_base(cfg.model_id)
    cfg.model_id = cfg.model_id or DEFAULT_MODEL_IDS.get(spec.id)
    if not cfg.model_id:
        raise SystemExit(f"--model_id is required for base {spec.id!r}")

    print(f"BASE {spec.id} model_id={cfg.model_id} backbone_quantization="
          f"{cfg.backbone_quantization} te_quantization={cfg.te_quantization} "
          f"resolution={cfg.resolution} rank={cfg.rank} "
          f"grad_ckpt={not cfg.no_grad_checkpointing}", flush=True)
    print(f"GPU {torch.cuda.get_device_name(0)} "
          f"total={_mib(torch.cuda.get_device_properties(0).total_memory):.0f}MiB", flush=True)

    stage = "load"
    try:
        # 1. Load (spec-driven pipeline + quantization + LoRA injection).
        t0 = time.time()
        model = load_diffusers_model(build_args(cfg), spec)
        print(f"LOAD seconds={time.time() - t0:.1f} kbit_prepared="
              f"{model.is_kbit_prepared}", flush=True)
        # Gradient checkpointing ownership mirrors what train_diffusers.py must do
        # (bd s6t.5): a k-bit backbone gets it from _prepare_kbit_backbone, an
        # unquantized one from the driver. Without this the bf16 config silently
        # measured an UNcheckpointed step and OOMed at 32 GB.
        if not cfg.no_grad_checkpointing and not model.is_kbit_prepared and \
                hasattr(model.backbone, "enable_gradient_checkpointing"):
            model.backbone.enable_gradient_checkpointing()
            print("GRAD_CKPT enabled_by_probe=True", flush=True)

        census("backbone", model.backbone)
        census("text_encoder", model.text_encoder)
        trainable = [p for p in model.backbone.parameters() if p.requires_grad]
        train_bytes = sum(p.numel() * p.element_size() for p in trainable)
        print(f"LORA trainable_tensors={len(trainable)} "
              f"params={sum(p.numel() for p in trainable) / 1e6:.1f}M "
              f"bytes={_mib(train_bytes):.0f}MiB", flush=True)
        report("after_load")

        # 2. Text conditioning (real encoder pass — this is where a resident
        #    Qwen encoder shows up in the peak).
        stage = "text_encode"
        # Stage components the way the driver does, not the way the loader left
        # them: train_diffusers.py brackets each use with
        # model.load_textenc_to_device / load_vae_to_device, because a loader is
        # free to park a component wherever it likes (the pre-quantized branch
        # places only the backbone; the VAE stays on CPU). Skipping this measures
        # a pipeline the driver never actually runs — and dies in the conv.
        model.load_textenc_to_device(torch.device("cuda"))
        captions = [cfg.caption] * cfg.batch_size
        with torch.no_grad():
            cond = encode_conditioning(model, captions, torch.device("cuda"))
        print(f"COND embeds={tuple(cond.embeds.shape)} mask="
              f"{None if cond.mask is None else tuple(cond.mask.shape)}", flush=True)
        report("text_encode")

        if cfg.free_te:
            stage = "free_te"
            del model.text_encoder
            model.text_encoder = None
            gc.collect()
            torch.cuda.empty_cache()
            report("te_freed")

        # 3. VAE encode (exercises spec.latent_norm_kind on the real VAE config).
        stage = "vae_encode"
        model.load_vae_to_device(torch.device("cuda"))
        pixels = torch.rand(cfg.batch_size, 3, cfg.resolution, cfg.resolution,
                            device="cuda") * 2 - 1
        with torch.no_grad():
            z = encode_latents(model, pixels, torch.device("cuda"))
        print(f"LATENTS shape={tuple(z.shape)} dtype={z.dtype}", flush=True)
        report("vae_encode")

        # 4. Forward + backward through spec.forward_adapter.
        stage = "train_step"
        torch.manual_seed(0)
        noise = torch.randn_like(z)
        cond = cond.to(device=z.device, dtype=z.dtype)
        # Timesteps must be *grid* values: scale_noise → index_for_timestep matches
        # them exactly against noise_scheduler.timesteps, so a continuous
        # rand()*1000 raises IndexError (the driver samples indices instead —
        # train_sana.py's _sample_timesteps, bd s6t.5).
        from core.flow_match_model import TrainFlowMatchEulerDiscreteScheduler

        indices = torch.randint(0, int(model.noise_scheduler.config.num_train_timesteps),
                                (cfg.batch_size,))
        timesteps = TrainFlowMatchEulerDiscreteScheduler.get_shifted_timesteps(
            indices, model.noise_scheduler.timesteps).to(z.device)
        for step in range(cfg.steps):
            loss, pred, _ = compute_diffusers_loss(
                model.backbone, model.noise_scheduler, z, cond, timesteps,
                spec=spec, noise=noise)
            loss.mean().backward()
            print(f"STEP {step} loss={loss.mean().item():.5f} pred={tuple(pred.shape)} "
                  f"alloc_after_backward={_mib(torch.cuda.memory_allocated()):.0f}MiB",
                  flush=True)
            if step == 0:
                report("first_step")     # includes any one-time allocator/workspace cost
            model.backbone.zero_grad(set_to_none=True)
            del loss, pred
            gc.collect()
        report("steady_state")
    except torch.OutOfMemoryError as exc:
        peak = _mib(torch.cuda.max_memory_allocated())
        print(f"OOM stage={stage} peak_alloc={peak:.0f}MiB "
              f"(requested/see message below)", flush=True)
        print(f"OOM_DETAIL {str(exc).splitlines()[0]}", flush=True)
        raise SystemExit(3)
    print("PROBE_COMPLETE", flush=True)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--base", default=None, help="registry id (zimage|krea2|sana|...); "
                   "defaults to detect_base(--model-id)")
    p.add_argument("--model-id", default=None, help="HF repo id or local pipeline dir")
    p.add_argument("--backbone-quantization", default="none", choices=list(VALID_QUANT_MODES))
    p.add_argument("--te-quantization", default="none", choices=list(VALID_QUANT_MODES))
    p.add_argument("--pipeline-max-memory", default=None,
                   help="max_memory budget for pipeline placement: bare size ('40GiB') "
                        "or JSON, e.g. '{\"cpu\": \"40GiB\"}' (bd 955)")
    p.add_argument("--resolution", type=int, default=1024,
                   help="square synthetic image side (snapped by the VAE, not bucketed)")
    p.add_argument("--batch-size", type=int, default=1)
    p.add_argument("--rank", type=int, default=16)
    p.add_argument("--steps", type=int, default=3)
    p.add_argument("--max-sequence-length", type=int, default=None,
                   help="defaults to spec.default_max_sequence_length")
    p.add_argument("--training-adapter", default=None,
                   help="frozen assistant LoRA (e.g. ostris/zimage_turbo_training_adapter)")
    p.add_argument("--caption", default="a photorealistic portrait of a fox in autumn light")
    p.add_argument("--no-grad-checkpointing", action="store_true",
                   help="turn gradient checkpointing OFF to size its VRAM saving")
    p.add_argument("--free-te", action="store_true",
                   help="drop the text encoder after encoding, emulating cached "
                        "prompt embeddings (what an ED2 run does after step 1)")
    return p.parse_args()


if __name__ == "__main__":
    probe(parse_args())
