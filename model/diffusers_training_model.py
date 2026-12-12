"""
DiffusersTrainingModel: spec-driven container, loader, and savers for any
modern diffusers base (SANA image/video and successors), replacing the
SANA-hardcoded implementation in model/sana_training_model.py.

Modeled on diffusers-ui ``backend/model_registry/loader.py::_load_modern_pipeline``
(see COMMON_BASE_NOTES.md §4/§8), extended for training:

- one load path driven by ``TrainBaseSpec`` (model/bases.py) — no per-model
  ``_load_<x>_pipeline`` functions;
- pipeline-level quantization via ``PipelineQuantizationConfig`` with separate
  inference-only (``--te_quantization`` over ``spec.quantize_infer``) and
  QLoRA trainable (``--backbone_quantization`` over ``spec.quantize_trainable``,
  gated on ``--lora``) mappings;
- frozen assistant / de-distillation LoRA support (``--training_adapter``,
  e.g. Ostris zimage_turbo_training_adapter): a PEFT adapter named
  ``training_adapter`` that is never trained, disabled during sampling via
  :meth:`DiffusersTrainingModel.disable_training_adapter`, and excluded from
  saves;
- the dispatcher invariant that quantized/accelerate-dispatched components are
  placed during load and NEVER ``.to()``-moved afterwards (``_is_dispatched``).

Legacy SD/SDXL training through model/training_model.py is untouched by this
module (epic scope boundary).
"""
from __future__ import annotations

import copy
import gc
import json
import logging
import os
import re
import shutil
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, Optional

import safetensors
import torch
import torch.nn as nn

from core.conditioning import (Y_EMBEDDING_PARAM, Y_EMBEDDING_SIDECAR,
                               Y_EMBEDDING_STATE_KEYS, seed_sana_y_buffer)
from model.bases import TrainBaseSpec, quant_backend
from model.dtype_utils import resolve_dtype
from model.mlx_affine import load_prequant_safetensors_dir
from optimizer.optimizers import EveryDreamOptimizer


# ---------------------------------------------------------------------------
# Placement helpers (also used by legacy callers via sana_training_model shim)
# ---------------------------------------------------------------------------

def _is_dispatched(module: nn.Module) -> bool:
    """Check if *module* is under accelerate dispatch (device_map or BitsAndBytes).

    When a module is dispatched, calling .to() raises:
        "You shouldn't move a model that is dispatched using accelerate hooks"
    """
    return hasattr(module, '_hf_hook') or getattr(module, 'hf_quantizer', None) is not None


def _ensure_video_vae_fp32(pipe, model_id, vae_cls=None) -> None:
    """Replace pipe.vae with a TRUE-float32 video VAE (official weight_dtype).

    bd g12.7: --sana_video_vae_dtype fp32 must never silently degrade to bf16. The old
    guard skipped whenever the pipeline was device_map-dispatched — which shipped
    te_quantization int4 ALWAYS triggers, even though the VAE itself is never quantized
    (it only inherits pipeline-level dispatch hooks). Rebuild the VAE fresh in fp32
    (an upcast cannot undo the bf16-rounded load — see 2up.3 D4b), undispatched:

      - dispatched VAE: capture the device its parameters actually sit on and place the
        rebuilt fp32 module there, so training sees it on-device with no accelerate hooks
        (the regular, now-functional load_vae_to_device() handles any later offload);
      - plain CPU load (te_quantization none): leave it on CPU — downstream device
        placement handles it exactly as for every other freshly built component.

    Raises RuntimeError rather than continuing with a bf16 VAE when fp32 cannot be
    honored: silent degradation of an explicitly requested parity flag invalidated the
    g12.4 probe, so the only acceptable failure modes are success or a loud stop.

    *vae_cls* is the AutoencoderKLWan-equivalent class; the generic loader passes
    it from ``spec.vae_class`` so bases other than SANA video are never silently
    rebuilt with a Wan decoder. Defaults to AutoencoderKLWan for legacy callers.
    """
    if vae_cls is None:
        from diffusers import AutoencoderKLWan as vae_cls

    old_vae = pipe.vae
    try:
        old_device = next(old_vae.parameters()).device
    except StopIteration:
        old_device = torch.device("cpu")
    dispatched = _is_dispatched(old_vae)

    try:
        new_vae = vae_cls.from_pretrained(model_id, subfolder="vae", torch_dtype=torch.float32)
    except Exception as exc:
        raise RuntimeError(
            "--sana_video_vae_dtype fp32 cannot be honored: rebuilding the Wan VAE in float32 "
            f"from {model_id} (subfolder='vae') failed: {exc}"
        ) from exc

    if dispatched and old_device.type != "cpu":
        new_vae.to(old_device)
    pipe.vae = new_vae
    del old_vae
    if torch.cuda.is_available():
        torch.cuda.empty_cache()  # return the bf16 VAE's segments to the allocator

    probe = next(pipe.vae.parameters())
    if probe.dtype != torch.float32:
        raise RuntimeError(
            f"--sana_video_vae_dtype fp32: rebuilt VAE came back as {probe.dtype}, not float32"
        )
    logging.info(
        " * [sana-video] VAE re-loaded in float32 (official weight_dtype)"
        f" on {probe.device}, undispatched"
        + (" (replaced device_map-dispatched bf16 VAE, bd g12.7)" if dispatched else "")
    )


# ---------------------------------------------------------------------------
# The model container
# ---------------------------------------------------------------------------

@dataclass
class DiffusersTrainingModel:
    """Holds all components of one modern diffusers base for training.

    ``backbone`` is the single trained component; ``spec`` (a
    ``TrainBaseSpec``) is the only source of model-specific knowledge.
    Legacy duck-type aliases (``unet``/``transformer``/``transformer_ema``/
    ``is_video``...) keep EveryDreamOptimizer, core/step.py, offload, and
    SampleGenerator working unchanged while steps 3-5 migrate them."""

    spec: TrainBaseSpec
    backbone: nn.Module
    text_encoder: nn.Module
    tokenizer: Any
    vae: nn.Module
    noise_scheduler: Any
    model_id: str

    # Multi-encoder pipelines (SD3-style); None for single-text-encoder bases.
    text_encoder_2: Optional[nn.Module] = None
    tokenizer_2: Any = None
    extra_components: dict[str, Any] = field(default_factory=dict)

    # Training state slots.
    backbone_ema: Optional[nn.Module] = None
    ema_working_dir: Optional[str] = None
    dpo_reference_backbone: Optional[nn.Module] = None
    teacher_backbone: Optional[nn.Module] = None
    self_flow_proj_head: Optional[nn.Module] = None
    anchor_base_params: Optional[dict] = None
    # LoRA adapter EMA: {comp: {adapter_param_name: tensor}} over trainable
    # (adapter) params only. None unless training with --lora + EMA.
    lora_ema: Optional[dict[str, dict[str, torch.Tensor]]] = None
    max_sequence_length: int = 300
    complex_human_instruction: list = field(default_factory=list)
    has_training_adapter: bool = False
    is_kbit_prepared: bool = False
    # Component -> quantization format AS LOADED (bd 8pz), derived from the
    # loader's realised state, never from the CLI flags alone. A pre-quantized
    # community repo whose int8 was dequantized to dense bf16 transport has no
    # backbone entry unless --backbone_quantization torchao_* re-quantized it
    # at load; an int8/quantized fallback text encoder does get one.
    components_quantized: dict[str, str] = field(default_factory=dict)
    # Class the pipeline was actually loaded as (custom remote-code pipelines
    # are not reachable via getattr(diffusers, name) after the fact).
    loaded_pipeline_class: Optional[type] = None

    # ---- Compatibility aliases ---------------------------------------------

    @property
    def unet(self) -> nn.Module:
        """Alias for backbone — satisfies EveryDreamOptimizer's model.unet access."""
        return self.backbone

    @property
    def transformer(self) -> nn.Module:
        """Legacy attribute name for the backbone (``spec.backbone_attr``)."""
        return self.backbone

    @property
    def transformer_ema(self) -> Optional[nn.Module]:
        """Alias for backbone_ema — one real field, never two."""
        return self.backbone_ema

    @transformer_ema.setter
    def transformer_ema(self, value: Optional[nn.Module]) -> None:
        self.backbone_ema = value

    @property
    def teacher_transformer(self) -> Optional[nn.Module]:
        return self.teacher_backbone

    @teacher_transformer.setter
    def teacher_transformer(self, value: Optional[nn.Module]) -> None:
        self.teacher_backbone = value

    @property
    def dpo_reference_transformer(self) -> Optional[nn.Module]:
        return self.dpo_reference_backbone

    @dpo_reference_transformer.setter
    def dpo_reference_transformer(self, value: Optional[nn.Module]) -> None:
        self.dpo_reference_backbone = value

    @property
    def is_video(self) -> bool:
        return self.spec.is_video

    @property
    def is_flow_matching(self) -> bool:
        """Signals to SampleGenerator that this model uses a flow-matching scheduler."""
        return self.spec.capabilities.flow_matching

    @property
    def is_sdxl(self) -> bool:
        """No spec-driven modern base is SDXL."""
        return False

    # ---- Core properties ---------------------------------------------------

    @property
    def device(self) -> torch.device:
        return next(self.backbone.parameters()).device

    @property
    def dtype(self) -> torch.dtype:
        return next(self.backbone.parameters()).dtype

    # ---- Inference pipeline builders ---------------------------------------

    def _resolve_pipeline_class(self) -> type:
        """Loaded class (custom remote-code pipelines) or the spec's diffusers name."""
        if self.loaded_pipeline_class is not None:
            return self.loaded_pipeline_class
        import diffusers
        cls = getattr(diffusers, self.spec.pipeline_class, None)
        if cls is None:
            raise RuntimeError(
                f"diffusers has no pipeline class {self.spec.pipeline_class!r} "
                f"(base {self.spec.id!r}); check the diffusers version pin."
            )
        return cls

    def _pipeline_components(self, scheduler) -> dict:
        kwargs = {
            self.spec.backbone_attr: self.backbone,
            "text_encoder": self.text_encoder,
            "tokenizer": self.tokenizer,
            "vae": self.vae,
            "scheduler": scheduler,
        }
        if self.text_encoder_2 is not None:
            kwargs["text_encoder_2"] = self.text_encoder_2
        if self.tokenizer_2 is not None:
            kwargs["tokenizer_2"] = self.tokenizer_2
        kwargs.update(self.extra_components)
        return kwargs

    def _default_inference_scheduler(self):
        if not self.spec.capabilities.flow_matching:
            return self.noise_scheduler
        from core.flow_match_model import SDPipelineInferenceFlowMatchEulerDiscreteScheduler
        return SDPipelineInferenceFlowMatchEulerDiscreteScheduler.from_config(
            self.noise_scheduler.config
        )

    def build_inference_pipeline(self, scheduler=None):
        """
        Returns a pipeline of ``spec.pipeline_class`` built from the live model
        components. Called by SampleGenerator.create_inference_pipe().

        scheduler: if None, constructs an SDPipelineInferenceFlowMatchEulerDiscreteScheduler
                   from the training scheduler's config. SampleGenerator always passes an
                   already-constructed inference scheduler here.
        """
        cls = self._resolve_pipeline_class()
        return cls(**self._pipeline_components(scheduler or self._default_inference_scheduler()))

    def build_ema_inference_pipeline(self, scheduler=None):
        """Like build_inference_pipeline but uses the EMA backbone weights.

        Returns None when no EMA weights are available.
        """
        if self.backbone_ema is None and self.ema_working_dir is None:
            return None
        cls = self._resolve_pipeline_class()
        backbone = self.backbone_ema if self.backbone_ema is not None else self.backbone
        components = self._pipeline_components(scheduler or self._default_inference_scheduler())
        components[self.spec.backbone_attr] = backbone
        return cls(**components)

    # ---- EMA disk-offload swap ----------------------------------------------

    @contextmanager
    def ema_inplace_swap(self):
        """Context manager for disk-offload EMA inference.

        Saves live backbone weights to a temporary backup, loads the EMA
        weights from disk into the live module in-place, yields for inference,
        then restores the live weights and cleans up the backup.
        """
        if self.ema_working_dir is None:
            raise RuntimeError("ema_inplace_swap requires disk-offload EMA (ema_device='disk')")

        import safetensors.torch as _st

        backup_path = os.path.join(self.ema_working_dir, "transformer_live_backup.safetensors")
        ema_path = os.path.join(self.ema_working_dir, "transformer_ema.safetensors")
        restored = False

        try:
            if os.path.isfile(ema_path):
                # Step 1: persist live weights
                logging.info(f"ema_inplace_swap: backing up live transformer → {backup_path}")
                live_sd = {
                    k: v.detach().cpu().contiguous()
                    for k, v in self.backbone.state_dict().items()
                }
                _st.save_file(live_sd, backup_path)
                del live_sd

                # Step 2: load EMA weights in-place
                target_dtype = next(self.backbone.parameters()).dtype
                target_device = next(self.backbone.parameters()).device
                logging.info(f"ema_inplace_swap: applying EMA transformer ({target_dtype} on {target_device})")
                ema_sd = _st.load_file(ema_path, device="cpu")
                named_params = dict(self.backbone.named_parameters())
                with torch.no_grad():
                    for k, ema_v in ema_sd.items():
                        if k in named_params:
                            named_params[k].data.copy_(
                                ema_v.to(dtype=target_dtype, device=target_device)
                            )
                del ema_sd, named_params

            yield  # inference runs here

        finally:
            # Restore live weights from backup
            if os.path.isfile(backup_path):
                target_dtype = next(self.backbone.parameters()).dtype
                target_device = next(self.backbone.parameters()).device
                logging.info(f"ema_inplace_swap: restoring live transformer from {backup_path}")
                live_sd = _st.load_file(backup_path, device="cpu")
                named_params = dict(self.backbone.named_parameters())
                with torch.no_grad():
                    for k, p in named_params.items():
                        if k in live_sd:
                            p.data.copy_(live_sd[k].to(dtype=target_dtype, device=target_device))
                del live_sd, named_params
                os.unlink(backup_path)

    # ---- Frozen training-adapter isolation -----------------------------------

    @contextmanager
    def disable_training_adapter(self):
        """Temporarily deactivate the frozen ``training_adapter`` PEFT adapter.

        Distilled turbo bases keep their assistant/de-distillation LoRA active
        for training, but sampling must run at the model's native turbo
        steps/CFG — i.e. with only the trainable ``default`` adapter active.
        No-op when no training adapter was loaded.
        """
        if not self.has_training_adapter:
            yield
            return
        backbone = self.backbone
        backbone.set_adapters(["default"])
        try:
            yield
        finally:
            backbone.set_adapters(["training_adapter", "default"])
            # Re-enable requires_grad happened with activation — keep the
            # assistant frozen (mirrors the loader invariant).
            _freeze_adapter(backbone, "training_adapter", quiet=True)

    # ---- Device offload helpers ---------------------------------------------

    def load_vae_to_device(self, device):
        """Move VAE to *device* (e.g. 'cuda' or 'cpu'). No-op if dispatched by accelerate."""
        if not _is_dispatched(self.vae):
            self.vae.to(device)

    def load_textenc_to_device(self, device):
        """Move text encoder to *device* (e.g. 'cuda' or 'cpu'). No-op if dispatched by accelerate."""
        if not _is_dispatched(self.text_encoder):
            self.text_encoder.to(device)


# ---------------------------------------------------------------------------
# The generic spec-driven loader
# ---------------------------------------------------------------------------

def load_diffusers_model(args, spec: TrainBaseSpec) -> DiffusersTrainingModel:
    """Load any modern diffusers base described by *spec*.

    Replaces ``load_sana_model``/``_load_sana_pipeline``: one code path driven
    by the spec's class names, dtype policy, quantization component lists,
    and LoRA/save config — extended with QLoRA and frozen training-adapter
    support. Freezes the text encoder(s) (unless the base declares
    ``te_trainable`` and the user enabled it) and the VAE.
    """
    y_buffer_mode = getattr(args, "sana_cond_dropout", "reencode") == "y_buffer"
    if y_buffer_mode and getattr(spec, "conditioning_kind", None) != "gemma_chi":
        raise ValueError(
            f"--sana_cond_dropout y_buffer is SANA-only: base {spec.id!r} uses "
            f"conditioning_kind {spec.conditioning_kind!r}. Use --cond_dropout "
            "with the default 'reencode' mode on this base."
        )

    if _detect_prequantized(args.model_id) == "mlx_affine":
        pipe, components_quantized = _load_prequantized_pipeline(args, spec)
    else:
        pipe = _load_diffusers_pipeline(args, spec)
        components_quantized = _record_pipeline_quantization(args, spec)

    # Cast the text encoder to the policy's default dtype — a no-op for the
    # shipped SANA configs, but required when the pipeline default is fp32.
    # Skipped when quantized: dispatched/hf-quantized modules must not be
    # .to()-moved.
    default_dtype = _default_dtype(spec)
    if not _is_dispatched(pipe.text_encoder):
        pipe.text_encoder.to(dtype=default_dtype)
    text_encoder_2 = getattr(pipe, "text_encoder_2", None)
    if text_encoder_2 is not None and not _is_dispatched(text_encoder_2):
        text_encoder_2.to(dtype=default_dtype)

    # Opt-in comparison-harness parity flag (bd 2up.3 / g12.7): official video
    # training runs the Wan VAE in float32. A .to(dtype) upcast CANNOT undo the
    # bf16-rounded load, so rebuild the VAE fresh from spec.vae_class instead
    # (never silently degrading, never hardcoding AutoencoderKLWan).
    if (spec.is_video
            and getattr(args, "sana_video_vae_dtype", "bf16") == "fp32"):
        from diffusers import AutoencoderKLWan
        vae_cls = _resolve_diffusers_class(spec.vae_class) or AutoencoderKLWan
        _ensure_video_vae_fp32(pipe, args.model_id, vae_cls=vae_cls)

    _freeze_inference_components(pipe, spec, args)

    if spec.reinit_scheduler:
        # Strip serialized scheduler state (e.g. baked flow-shift) — after
        # BOTH load branches. Do not "optimize" away.
        pipe.scheduler = type(pipe.scheduler).from_config(pipe.scheduler.config)

    noise_scheduler = _build_training_scheduler(pipe, spec, args)

    model = DiffusersTrainingModel(
        spec=spec,
        backbone=getattr(pipe, spec.backbone_attr),
        text_encoder=pipe.text_encoder,
        tokenizer=pipe.tokenizer,
        vae=pipe.vae,
        noise_scheduler=noise_scheduler,
        model_id=args.model_id,
        text_encoder_2=getattr(pipe, "text_encoder_2", None),
        tokenizer_2=getattr(pipe, "tokenizer_2", None),
        max_sequence_length=(getattr(args, "max_sequence_length", None)
                             or spec.default_max_sequence_length),
        complex_human_instruction=getattr(args, "complex_human_instruction", []) or [],
        components_quantized=components_quantized,
        loaded_pipeline_class=type(pipe),
    )

    _check_video_runtime_deps(spec)
    _prepare_kbit_backbone(args, model)
    _apply_anchor_reg(pipe, model, args)
    _load_teacher_backbone(pipe, model, args, spec)

    pretrained_y = None
    if args.resume_from is not None:
        logging.info(f" * Resuming from {args.resume_from}")
        # y_buffer mode: the ED/official spelling of the SANA null buffer is
        # not on the module yet (it is attached below, after LoRA injection, so
        # peft's base freeze skips it). Extract it here instead of tripping
        # the strict load, and hand it to the seeder.
        pretrained_y = _load_backbone_checkpoint(
            model.backbone, args.resume_from,
            pop_keys=Y_EMBEDDING_STATE_KEYS if y_buffer_mode else (),
        )

    _apply_lora(args, model, pipe, spec)
    if y_buffer_mode:
        if pretrained_y is None and getattr(args, "lora_resume", None):
            pretrained_y = _load_y_embedding_sidecar(args.lora_resume)
        seed_sana_y_buffer(model, pretrained=pretrained_y)
        if getattr(args, "offload_text_encoder", False):
            # seeding woke the TE up for the ''-encode fallback
            model.load_textenc_to_device("cpu")
    _apply_self_flow(args, model, pipe, spec)
    _log_ema_resume_hint(args, model)

    return model


def _default_dtype(spec: TrainBaseSpec) -> torch.dtype:
    """Resolved 'default' dtype of the spec's dtype policy (scalar if scalar)."""
    resolved = resolve_dtype(spec.dtype_policy)
    return resolved["default"] if isinstance(resolved, dict) else resolved


def _resolve_diffusers_class(name: str):
    import diffusers
    return getattr(diffusers, name, None)


def _resolve_custom_pipeline_arg(model_id: str, module_name: str) -> str:
    """Remote-code pipeline argument: bare module name for HF repos, absolute
    .py path inside the dir for local installs (COMMON_BASE_NOTES.md §4.3 —
    diffusers' name-based lookup targets the Hub cache, not arbitrary dirs)."""
    if os.path.isdir(model_id):
        py = os.path.join(model_id, f"{module_name}.py")
        if not os.path.isfile(py):
            raise RuntimeError(
                f"{model_id!r} is missing {module_name}.py — local custom-pipeline installs "
                f"must be a COMPLETE copy of the repo (the pipeline class ships as remote code inside it)."
            )
        return py
    return module_name


def _bnb_mode_kwargs(mode: str) -> dict:
    if mode == "int8":
        return dict(load_in_8bit=True)
    return dict(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )


#: torchao width → the torchao.quantization config CLASS implementing it. torchao
#: 0.7+ replaced the ``int8_weight_only()`` factories with these classes, so the
#: names are data here and resolved by getattr (a missing class means an old
#: torchao, which is a clear error rather than an ImportError at call depth).
_TORCHAO_CONFIGS: dict[str, str] = {
    "int8": "Int8WeightOnlyConfig",
    "int4": "Int4WeightOnlyConfig",
    "fp8": "Float8WeightOnlyConfig",
}


def _torchao_quant_type(bits: str):
    """Instantiated torchao config for one width (``int8`` | ``int4`` | ``fp8``)."""
    import torchao

    from model.bases import VALID_QUANT_MODES

    name = _TORCHAO_CONFIGS.get(bits)
    if name is None:   # guarded by quant_backend today; keeps this callable honest
        raise ValueError(
            f"TorchAO implements {', '.join(sorted(_TORCHAO_CONFIGS))} "
            f"(valid modes: {', '.join(VALID_QUANT_MODES)})"
        )
    if not hasattr(torchao.quantization, name):
        raise RuntimeError(
            f"torchao {getattr(torchao, '__version__', '?')} exposes no {name} — "
            f"--*-quantization torchao_{bits} needs torchao >= 0.7 (config-class API)"
        )
    return getattr(torchao.quantization, name)()


def _quant_config(mode: str, role: str):
    """One quantization mode → the config object for the component's library.

    *role* is ``"infer"`` (a frozen component loaded through ``transformers``) or
    ``\"trainable\"`` (the backbone, loaded through ``diffusers``). The two libraries
    ship same-named but distinct config classes and each ``from_pretrained`` only
    accepts its own, which is why bitsandbytes already branched here (s6t.2) and
    why TorchAO has to as well. ``"none"`` returns None.
    """
    backend, bits = quant_backend(mode)
    if backend == "none":
        return None

    if backend == "torchao":
        quant_type = _torchao_quant_type(bits)
        if role == "trainable":
            from diffusers import TorchAoConfig as QuantConfig
        else:
            from transformers import TorchAoConfig as QuantConfig
        return QuantConfig(quant_type=quant_type)

    if role == "trainable":
        from diffusers import BitsAndBytesConfig as QuantConfig
    else:
        from transformers import BitsAndBytesConfig as QuantConfig
    return QuantConfig(**_bnb_mode_kwargs(bits))


def _is_quantized(mode: str) -> bool:
    """True for any mode that quantizes; raises ValueError on an unknown string
    (previously a typo silently meant 'no quantization')."""
    return quant_backend(mode)[0] != "none"


def _build_quant_mapping(args, spec: TrainBaseSpec) -> dict:
    """Per-component quant_mapping for pipeline-level PipelineQuantizationConfig.

    One code path handles uniform and mixed quantization and both backends (e.g.
    text encoder int4 on bitsandbytes + backbone torchao_int8). Inference-only
    components (spec.quantize_infer, driven by --te_quantization) get the
    transformers config class; QLoRA trainable components
    (spec.quantize_trainable, driven by --backbone_quantization) get the diffusers
    one — see :func:`_quant_config`. The VAE is never quantizable and is asserted
    absent.
    """
    mapping: dict[str, Any] = {}
    te_q = getattr(args, "te_quantization", "none")
    backbone_q = getattr(args, "backbone_quantization", "none")

    if _is_quantized(te_q):
        if not (spec.capabilities.quantization_infer and spec.quantize_infer):
            raise ValueError(
                f"{spec.label} does not support quantizing inference components "
                f"(spec.quantize_infer is empty / capability off); remove --te_quantization."
            )
        for component in spec.quantize_infer:
            mapping[component] = _quant_config(te_q, "infer")

    if _is_quantized(backbone_q):
        if not getattr(args, "lora", False):
            raise ValueError(
                "--backbone_quantization requires --lora: QLoRA is the only supported "
                "quantized-training mode — full-weight training on quantized weights "
                "is unsupported."
            )
        if not (spec.capabilities.quantization_trainable and spec.quantize_trainable):
            raise ValueError(
                f"{spec.label} does not support backbone quantization "
                f"(spec.quantize_trainable is empty / capability off); remove "
                f"--backbone_quantization."
            )
        for component in spec.quantize_trainable:
            mapping[component] = _quant_config(backbone_q, "trainable")

    assert "vae" not in mapping, "VAE must never be quantized"
    return mapping


def parse_pipeline_max_memory(value):
    """Parse --pipeline_max_memory into an accelerate max_memory dict.

    Accepts None/"" (-> None), a bare size for the CPU budget ("40GiB"), or a
    JSON object of device -> budget: '{"cpu": "40GiB", "0": "15GiB"}'. Budgets
    are int bytes or a size string like 512MB / 40GiB (units pass to
    accelerate unchanged). Keys must be "cpu", "cuda", or a device index.
    Raises ValueError (loudly, with an example) on anything else.
    """
    if value is None or str(value).strip() == "":
        return None
    text = str(value).strip()
    if text.startswith("{"):
        try:
            raw = json.loads(text)
        except json.JSONDecodeError as exc:
            raise ValueError(
                '--pipeline_max_memory is not valid JSON: ' + str(exc) +
                '. Example: \'{"cpu": "40GiB"}\'') from exc
        if not isinstance(raw, dict):
            raise ValueError(
                '--pipeline_max_memory JSON must be an object mapping device -> '
                'budget, e.g. \'{"cpu": "40GiB", "0": "15GiB"}\'')
    else:
        raw = {"cpu": text}  # bare size = CPU budget shorthand

    size_re = re.compile(r"^\d+(\.\d+)?\s*(K|M|G|T)i?B$", re.IGNORECASE)
    parsed = {}
    for key, budget in raw.items():
        if isinstance(key, int) and not isinstance(key, bool):
            norm_key = key
        elif isinstance(key, str) and key.strip().isdigit():
            norm_key = int(key)
        elif isinstance(key, str) and key.strip().lower() in ("cpu", "cuda"):
            norm_key = key.strip().lower()
        else:
            raise ValueError(
                f"--pipeline_max_memory key {key!r} must be 'cpu', 'cuda', or a "
                "device index")
        if isinstance(budget, bool) or not isinstance(budget, (int, str)):
            raise ValueError(
                f"--pipeline_max_memory budget for {key!r} must be int bytes or a "
                'size string like "40GiB"')
        if isinstance(budget, str) and not size_re.match(budget.strip()):
            raise ValueError(
                f"--pipeline_max_memory budget {budget!r} for {key!r} is not a size "
                '(expected e.g. "40GiB", "40960MB", or int bytes)')
        parsed[norm_key] = budget
    return parsed or None


def _load_diffusers_pipeline(args, spec: TrainBaseSpec):
    """from_pretrained the spec's pipeline class with dtype policy, remote-code
    opt-in gate, and optional pipeline-level quantization."""
    from diffusers import PipelineQuantizationConfig

    kwargs: dict[str, Any] = {"dtype": resolve_dtype(spec.dtype_policy)}

    if spec.custom_pipeline:
        if not getattr(args, "trust_remote_code", False):
            raise RuntimeError(
                f"Base {spec.id!r} executes custom Python code shipped in the model repo "
                f"({spec.custom_pipeline}.py) — a trainer runs that code during long "
                f"unattended jobs, so it is opt-in: pass --trust_remote_code to confirm. "
                f"{spec.load_error_hint or ''}"
            )
        kwargs["custom_pipeline"] = _resolve_custom_pipeline_arg(args.model_id, spec.custom_pipeline)
        kwargs["trust_remote_code"] = True

    quant_mapping = _build_quant_mapping(args, spec)
    if quant_mapping:
        # Placement must happen during load (bnb weights cannot be .to()-moved
        # afterwards) — device_map="balanced" does it, and all later code must
        # never move dispatched components.
        kwargs["quantization_config"] = PipelineQuantizationConfig(quant_mapping=quant_mapping)
        kwargs["device_map"] = "balanced"

    # Explicit placement budget (bd 955): without it, "balanced" sizes the map
    # from whatever system RAM is free, and hosts whose RAM is below the
    # pipeline footprint get pushed into the CPU-offload branch (components
    # left on meta, materialized per-forward) — the branch where bitsandbytes
    # modules crash at dispatch (meta quant_state x state_dict probe). A
    # user-supplied max_memory asserts a real budget instead. Applies to the
    # quantized path; on an unquantized load it also opts into dispatch, which
    # _is_dispatched() guards already handle.
    max_memory = parse_pipeline_max_memory(getattr(args, "pipeline_max_memory", None))
    if max_memory is not None:
        kwargs["max_memory"] = max_memory
        kwargs.setdefault("device_map", "balanced")

    if spec.custom_pipeline:
        from diffusers import DiffusionPipeline
        pipeline_cls = DiffusionPipeline
    else:
        pipeline_cls = _resolve_diffusers_class(spec.pipeline_class)
        if pipeline_cls is None:
            raise RuntimeError(
                f"diffusers has no pipeline class {spec.pipeline_class!r} (base {spec.id!r})"
            )

    try:
        pipe = pipeline_cls.from_pretrained(args.model_id, **kwargs)
    except Exception as exc:
        hint = f" | {spec.load_error_hint}" if spec.load_error_hint else ""
        # Known upstream trap (bd 955, bnb#1525 family): bitsandbytes modules
        # dispatch off meta quant-state tensors when device_map left components
        # CPU-offloaded (host RAM below pipeline footprint). Name the escape
        # routes instead of leaving a raw meta-tensor traceback.
        if quant_mapping and "meta tensor" in str(exc).lower():
            hint += (" | If this host's system RAM is smaller than the pipeline's "
                     "bf16 footprint, 'balanced' dispatch CPU-offloads components "
                     "(left on meta) and bitsandbytes crashes there (known upstream "
                     "bug). Fix: raise the budget with --pipeline_max_memory "
                     '(e.g. \'{"cpu": "40GiB"}\'), or switch the affected *_quantization '
                     "mode to torchao_int8/torchao_fp8, which survive offload.")
        elif quant_mapping and re.search(r"out of memory|CUDA OOM", str(exc), re.IGNORECASE):
            hint += (" | Quantized loading is VRAM-sensitive: components are placed "
                     "during load and never moved — shrink --resolution/batch, free "
                     "other GPU processes, or use a smaller quantization mode.")
        raise RuntimeError(f"Failed to load {spec.pipeline_class} from {args.model_id!r}: {exc}{hint}") from exc

    return pipe


def _detect_prequantized(model_id: str) -> str | None:
    """Detect whether *model_id* ships an MLX-affine pre-quantized repo.

    Inspects root ``quantization.json`` (either top-level ``mode == "affine"``
    or per-layer entries in ``layers[]`` carrying ``mode == "affine"``). Returns
    ``"mlx_affine"`` when matched, otherwise ``None``.
    """
    if not model_id:
        return None
    if os.path.isdir(model_id):
        qjson_path = os.path.join(model_id, "quantization.json")
        if not os.path.isfile(qjson_path):
            return None
    else:
        try:
            from huggingface_hub import hf_hub_download
            qjson_path = hf_hub_download(model_id, "quantization.json")
        except Exception:
            return None

    try:
        with open(qjson_path, "r", encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, json.JSONDecodeError):
        return None

    if not isinstance(data, dict):
        return None
    if data.get("mode") == "affine":
        return "mlx_affine"
    layers = data.get("layers")
    if isinstance(layers, list) and any(
        isinstance(entry, dict) and entry.get("mode") == "affine" for entry in layers
    ):
        return "mlx_affine"
    return None


def _record_pipeline_quantization(args, spec: TrainBaseSpec) -> dict[str, str]:
    """Derive realised ``components_quantized`` map for a standard pipeline load."""
    recorded: dict[str, str] = {}
    te_q = getattr(args, "te_quantization", "none")
    backbone_q = getattr(args, "backbone_quantization", "none")
    if _is_quantized(te_q):
        for comp in spec.quantize_infer:
            recorded[comp] = te_q
    if _is_quantized(backbone_q):
        for comp in spec.quantize_trainable:
            recorded[comp] = backbone_q
    return recorded


def _resolve_prequant_repo_dir(model_id: str) -> str:
    """Return a local directory for a pre-quantized repo (downloading non-TE files if Hub)."""
    if os.path.isdir(model_id):
        return model_id
    from huggingface_hub import snapshot_download
    return snapshot_download(model_id, ignore_patterns=["text_encoder/*"])


def _load_prequant_backbone(
    repo_dir: str,
    args,
    spec: TrainBaseSpec,
    default_dtype: torch.dtype,
    components_quantized: dict[str, str],
) -> nn.Module:
    """Meta-build, MLX-affine dequantize, and optionally torchao-quantize the backbone.

    Sequenced to keep peak host RAM bounded on 15-16 GB machines: dequantize to
    CPU bf16, free the state dict, run ``torchao.quantize_`` on CPU, and move
    to CUDA before the text encoder is loaded.
    """
    backbone_q = getattr(args, "backbone_quantization", "none")
    backend, bits = quant_backend(backbone_q)
    if backend == "bnb":
        raise ValueError(
            f"Component {spec.backbone_attr!r} in {args.model_id!r} is pre-quantized "
            f"(mlx_affine) and cannot be combined with --backbone_quantization {backbone_q!r}; "
            f"use 'none' or a torchao_* mode."
        )
    if backend != "none":
        if not getattr(args, "lora", False):
            raise ValueError(
                "--backbone_quantization requires --lora: QLoRA is the only supported "
                "quantized-training mode — full-weight training on quantized weights "
                "is unsupported."
            )
        if not (spec.capabilities.quantization_trainable and spec.quantize_trainable):
            raise ValueError(
                f"{spec.label} does not support backbone quantization "
                f"(spec.quantize_trainable is empty / capability off); remove "
                f"--backbone_quantization."
            )

    backbone_cls = _resolve_diffusers_class(spec.backbone_class)
    if backbone_cls is None:
        raise RuntimeError(
            f"diffusers has no backbone class {spec.backbone_class!r} (base {spec.id!r})"
        )

    transformer_dir = os.path.join(repo_dir, spec.backbone_attr)
    config = backbone_cls.load_config(transformer_dir)
    with torch.device("meta"):
        backbone = backbone_cls.from_config(config)

    state_dict = load_prequant_safetensors_dir(transformer_dir, out_dtype=default_dtype)
    backbone.load_state_dict(state_dict, strict=True, assign=True)
    del state_dict
    gc.collect()
    # Unquantized tensors in MLX-affine shards (norms, biases, small linears)
    # are stored as F32 and pass through untouched; align the whole backbone
    # to default_dtype before quantize_() or forward.
    backbone.to(dtype=default_dtype)

    if backend == "torchao":
        from torchao.quantization import quantize_
        quantize_(backbone, _torchao_quant_type(bits))
        gc.collect()
        if torch.cuda.is_available():
            backbone.to("cuda")
        components_quantized[spec.backbone_attr] = backbone_q

    return backbone


def _load_prequant_scheduler(repo_dir: str, spec: TrainBaseSpec):
    """Load scheduler standalone from *repo_dir*/scheduler."""
    sched_dir = os.path.join(repo_dir, "scheduler")
    sched_cls = None
    cfg_path = os.path.join(sched_dir, "scheduler_config.json")
    if os.path.isfile(cfg_path):
        try:
            with open(cfg_path, "r", encoding="utf-8") as f:
                cls_name = json.load(f).get("_class_name")
            if cls_name:
                sched_cls = _resolve_diffusers_class(cls_name)
        except (OSError, json.JSONDecodeError):
            pass
    if sched_cls is None:
        from diffusers import FlowMatchEulerDiscreteScheduler
        sched_cls = FlowMatchEulerDiscreteScheduler
    return sched_cls.from_pretrained(repo_dir, subfolder="scheduler")


def _load_prequant_text_encoder(
    args,
    spec: TrainBaseSpec,
    default_dtype: torch.dtype,
    components_quantized: dict[str, str],
):
    """Load the fallback dense/quantized text encoder from ``spec.prequant_te_fallback``."""
    te_q = getattr(args, "te_quantization", "none")
    te_kwargs: dict[str, Any] = {"subfolder": "text_encoder", "dtype": default_dtype}
    if _is_quantized(te_q):
        if not (spec.capabilities.quantization_infer and spec.quantize_infer):
            raise ValueError(
                f"{spec.label} does not support quantizing inference components "
                f"(spec.quantize_infer is empty / capability off); remove --te_quantization."
            )
        te_kwargs["quantization_config"] = _quant_config(te_q, "infer")
        te_kwargs["device_map"] = "balanced"
        max_memory = parse_pipeline_max_memory(getattr(args, "pipeline_max_memory", None))
        if max_memory is not None:
            te_kwargs["max_memory"] = max_memory
        components_quantized["text_encoder"] = te_q

    te_source = spec.prequant_te_fallback
    if not te_source:
        raise RuntimeError(
            f"Pre-quantized repo {args.model_id!r} cannot load its pre-quantized text_encoder "
            f"in v1 and base {spec.id!r} defines no prequant_te_fallback."
        )
    from transformers import AutoModel
    return AutoModel.from_pretrained(te_source, **te_kwargs)


def _load_prequantized_pipeline(args, spec: TrainBaseSpec) -> tuple[Any, dict[str, str]]:
    """Standalone component load for MLX-affine pre-quantized repos (bd 8pz / uy8)."""
    components_quantized: dict[str, str] = {}
    repo_dir = _resolve_prequant_repo_dir(args.model_id)

    resolved_dtype = resolve_dtype(spec.dtype_policy)
    default_dtype = resolved_dtype["default"] if isinstance(resolved_dtype, dict) else resolved_dtype
    vae_dtype = (
        resolved_dtype.get("vae", default_dtype)
        if isinstance(resolved_dtype, dict)
        else default_dtype
    )

    backbone = _load_prequant_backbone(repo_dir, args, spec, default_dtype, components_quantized)

    vae_cls = _resolve_diffusers_class(spec.vae_class)
    if vae_cls is None:
        raise RuntimeError(f"diffusers has no VAE class {spec.vae_class!r} (base {spec.id!r})")
    vae = vae_cls.from_pretrained(repo_dir, subfolder="vae", torch_dtype=vae_dtype)

    scheduler = _load_prequant_scheduler(repo_dir, spec)
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(repo_dir, subfolder="tokenizer")
    text_encoder = _load_prequant_text_encoder(args, spec, default_dtype, components_quantized)

    pipeline_cls = _resolve_diffusers_class(spec.pipeline_class)
    if pipeline_cls is None:
        raise RuntimeError(
            f"diffusers has no pipeline class {spec.pipeline_class!r} (base {spec.id!r})"
        )
    pipe = pipeline_cls(
        scheduler=scheduler,
        vae=vae,
        text_encoder=text_encoder,
        tokenizer=tokenizer,
        **{spec.backbone_attr: backbone},
    )
    return pipe, components_quantized


def _prepare_kbit_backbone(args, model: DiffusersTrainingModel) -> None:
    """QLoRA gradient-checkpointing ownership: a k-bit backbone needs gradient
    checkpointing, and train_diffusers.py must skip
    backbone.enable_gradient_checkpointing() when model.is_kbit_prepared is True
    to avoid double-enabling conflicts/warnings.

    Gradient checkpointing is enabled through the diffusers ``ModelMixin`` API for
    BOTH backends, and peft's helper is deliberately NOT asked to do it: with
    ``use_gradient_checkpointing=True`` it calls ``model.enable_input_require_grads()``
    and, when that attribute is absent, falls back to
    ``model.get_input_embeddings().register_forward_hook(...)`` — diffusers
    transformers have neither, so ``--backbone_quantization`` died with
    ``AttributeError: 'ZImageTransformer2DModel' object has no attribute
    'get_input_embeddings'`` (measured on-box 2026-12-10). SANA never hit this only
    because its spec still declares an empty ``quantize_trainable``. What peft's
    helper remains responsible for is the bitsandbytes-specific fp16→fp32 module
    upcast, which it performs without touching embeddings once gradient
    checkpointing is left to us.
    """
    backbone_q = (
        model.components_quantized.get(model.spec.backbone_attr)
        or getattr(args, "backbone_quantization", "none")
    )
    backend, _ = quant_backend(backbone_q)
    if backend == "none":
        return

    if hasattr(model.backbone, "enable_gradient_checkpointing"):
        model.backbone.enable_gradient_checkpointing()

    if backend == "bnb":
        from peft import prepare_model_for_kbit_training
        prepare_model_for_kbit_training(model.backbone, use_gradient_checkpointing=False)

    model.is_kbit_prepared = True


def _freeze_inference_components(pipe, spec: TrainBaseSpec, args) -> None:
    """Freeze VAE always; text encoders unless trainable per spec + args."""
    te_train = (
        spec.capabilities.te_trainable
        and not getattr(args, "disable_textenc_training", True)
    )
    encoders = [pipe.text_encoder]
    if getattr(pipe, "text_encoder_2", None) is not None:
        encoders.append(pipe.text_encoder_2)
    for text_encoder in encoders:
        if te_train:
            continue
        for p in text_encoder.parameters():
            p.requires_grad_(False)
    for p in pipe.vae.parameters():
        p.requires_grad_(False)


def _build_training_scheduler(pipe, spec: TrainBaseSpec, args):
    """Wrap the serialized scheduler with the training-aware flow scheduler
    when the base is flow-matching, applying the resolved flow shift."""
    if not spec.capabilities.flow_matching:
        return pipe.scheduler

    from core.flow_match_model import TrainFlowMatchEulerDiscreteScheduler
    noise_scheduler = TrainFlowMatchEulerDiscreteScheduler.from_config(pipe.scheduler.config)

    # Flow shift precedence: explicit CLI arg (incl. the legacy
    # --sana_flow_shift harness flag) > spec default (None = train at the
    # serialized/1.0 behaviour).
    flow_shift = getattr(args, "sana_flow_shift", None)
    if flow_shift is None:
        flow_shift = spec.default_flow_shift
    if flow_shift is not None:
        noise_scheduler.set_training_shift(flow_shift)
        logging.info(f" * [{spec.id}] training flow shift rebuilt to {flow_shift}")
    return noise_scheduler


def _check_video_runtime_deps(spec: TrainBaseSpec) -> None:
    if not spec.is_video:
        return
    try:
        import imageio_ffmpeg  # noqa: F401
    except ImportError:
        raise ImportError(
            f"{spec.pipeline_class} requires imageio-ffmpeg, or you'll get green frames when generating. "
            "Install it with: pip install imageio-ffmpeg"
        )


def _apply_anchor_reg(pipe, model: DiffusersTrainingModel, args) -> None:
    if getattr(args, "anchor_reg_alpha", 0) > 0:
        from core.anchor_reg import capture_base_params
        device_capture = 'cpu' if args.anchor_reg_cpu_offload else pipe.device
        dtype_capture = torch.float32 if args.anchor_reg_cpu_offload else pipe.dtype
        model.anchor_base_params = capture_base_params(
            model.backbone, device=device_capture, dtype=dtype_capture
        )
        logging.info(f"Captured anchor base params ({len(model.anchor_base_params)} tensors, "
                     f"device={device_capture}, dtype={dtype_capture})")


def _load_teacher_backbone(pipe, model: DiffusersTrainingModel, args, spec: TrainBaseSpec) -> None:
    if not (getattr(args, "teacher", None) and len(args.teacher) > 0):
        return
    print(" * loading teacher from", args.teacher[0])
    if args.teacher_model_id is None:
        model.teacher_backbone = copy.deepcopy(getattr(pipe, spec.backbone_attr))
    else:
        backbone_cls = _resolve_diffusers_class(spec.backbone_class)
        model.teacher_backbone = backbone_cls.from_pretrained(
            args.teacher_model_id, subfolder=spec.backbone_attr
        )
    _load_backbone_checkpoint(model.teacher_backbone, args.teacher[0])

    model.teacher_backbone.requires_grad_(False)
    model.teacher_backbone.eval()
    model.teacher_backbone.to(device=pipe.device, dtype=pipe.dtype)


def _split_adapter_path(path: str) -> tuple[str, str | None]:
    """Standalone .safetensors file → (parent dir, weight_name); repo id or
    directory → (path, None) — the pipe.load_lora_weights() calling convention."""
    if os.path.isfile(path):
        return os.path.dirname(path) or ".", os.path.basename(path)
    return path, None


def _detect_adapter_prefix(path: str) -> str | None:
    """Safetensors header prefix for the transformer-route load_lora_adapter
    call (COMMON_BASE_NOTES.md §5.5): 'transformer' when keys carry the
    diffusers component prefix, None for bare/converted layouts."""
    file_path = path
    if os.path.isdir(path):
        file_path = next((os.path.join(path, f) for f in sorted(os.listdir(path))
                          if f.endswith(".safetensors")), "")
    if not file_path.endswith(".safetensors") or not os.path.isfile(file_path):
        return None
    try:
        with open(file_path, "rb") as f:
            header_len = int.from_bytes(f.read(8), "little")
            header = json.loads(f.read(header_len))
    except (OSError, ValueError):
        return None
    keys = [k for k in header if k != "__metadata__"]
    if keys and all(k.startswith("transformer.") for k in keys):
        return "transformer"
    return None


def _load_named_adapter(pipe, backbone, path: str, adapter_name: str, spec: TrainBaseSpec) -> None:
    """Attach a named PEFT adapter per the spec's lora_target route.

    'pipeline' → pipe.load_lora_weights (native mixin, community-format
    converters included); 'transformer' → backbone.load_lora_adapter with
    safetensors-header prefix detection.
    """
    if spec.lora_target == "pipeline":
        load_dir, weight_name = _split_adapter_path(path)
        if weight_name is None:
            pipe.load_lora_weights(load_dir, adapter_name=adapter_name)
        else:
            pipe.load_lora_weights(load_dir, weight_name=weight_name, adapter_name=adapter_name)
    else:
        backbone.load_lora_adapter(
            path, adapter_name=adapter_name, prefix=_detect_adapter_prefix(path)
        )


def _freeze_adapter(backbone: nn.Module, adapter_name: str, quiet: bool = False) -> None:
    """requires_grad=False on every parameter belonging to *adapter_name*."""
    frozen = 0
    for name, param in backbone.named_parameters():
        if f".{adapter_name}." in name or name.endswith(f".{adapter_name}"):
            param.requires_grad_(False)
            frozen += 1
    log = logging.debug if quiet else logging.info
    log(f" * Frozen {frozen} '{adapter_name}' adapter parameters")


def _apply_lora(args, model: DiffusersTrainingModel, pipe, spec: TrainBaseSpec) -> None:
    """Trainable 'default' adapter + optional frozen 'training_adapter'."""
    training_adapter = getattr(args, "training_adapter", None)
    if training_adapter and not args.lora:
        raise ValueError(
            "--training_adapter requires --lora: the assistant/de-distillation LoRA "
            "is only meaningful alongside the trainable LoRA it conditions."
        )

    if args.lora:
        if args.lora_resume is not None:
            logging.info(f" * Loading LoRA adapter from {args.lora_resume}")
            _load_named_adapter(pipe, model.backbone, args.lora_resume, "default", spec)
        else:
            from model.training_model import apply_lora_training_config
            apply_lora_training_config(
                args,
                unet=model.backbone,
                backbone_target_modules=spec.lora_targets.get("backbone"),
                te_target_modules=spec.lora_targets.get("text_encoder"),
                adapter_name="default",
            )

    if training_adapter:
        logging.info(f" * Loading frozen training adapter from {training_adapter}")
        _load_named_adapter(pipe, model.backbone, training_adapter, "training_adapter", spec)
        _freeze_adapter(model.backbone, "training_adapter")
        model.has_training_adapter = True

    if model.has_training_adapter:
        # Both adapters active for training; peft's set_adapters() re-enables
        # requires_grad on every enabled adapter, so the assistant must be
        # re-frozen after activation — otherwise the optimizer trains it.
        model.backbone.set_adapters(["training_adapter", "default"])
        _freeze_adapter(model.backbone, "training_adapter", quiet=True)


def _apply_self_flow(args, model: DiffusersTrainingModel, pipe, spec: TrainBaseSpec) -> None:
    if getattr(args, "self_flow_p", 0) <= 0:
        return
    if not spec.capabilities.self_flow_ok:
        raise ValueError(
            f"--self_flow_p is not supported on base {spec.id!r} (capabilities.self_flow_ok is False)."
        )
    injector = _SELF_FLOW_INJECTORS.get(spec.forward_adapter)
    if injector is None:
        raise ValueError(
            f"No self-flow injector registered for forward_adapter {spec.forward_adapter!r} "
            f"(base {spec.id!r})."
        )
    logging.info(f" * Initializing Self-Flow components (p={args.self_flow_p})")
    injector(model=model, pipe=pipe)
    if args.resume_from is not None:
        _try_load_self_flow_state(model, os.path.dirname(args.resume_from))


def _log_ema_resume_hint(args, model: DiffusersTrainingModel) -> None:
    from model.training_model import get_use_ema_decay_training
    if not get_use_ema_decay_training(args):
        return
    if getattr(args, "lora", False):
        lora_ema_sidecar = os.path.join(args.lora_resume, "lora_ema.safetensors") if args.lora_resume else None
        if lora_ema_sidecar and os.path.isfile(lora_ema_sidecar):
            logging.info(f" * Found LoRA EMA sidecar at {lora_ema_sidecar} — will load in _init_sana_ema")
        else:
            logging.info(" * LoRA EMA: no sidecar found — EMA will start toward the identity LoRA start point in _init_sana_ema")
    elif args.resume_from is not None:
        ema_sidecar = os.path.join(os.path.dirname(args.resume_from), "transformer_ema.safetensors")
        if os.path.isfile(ema_sidecar):
            logging.info(f" * Found EMA sidecar at {ema_sidecar} — will load in _init_sana_ema")
        else:
            logging.info(" * No EMA sidecar found — initialising main EMA from current weights")


def _load_backbone_checkpoint(backbone: nn.Module, checkpoint_path: str,
                              pop_keys: tuple = ()) -> Optional[torch.Tensor]:
    """Loads a safetensors checkpoint into the backbone in-place.

    *pop_keys*: state-dict spellings to extract (returning the first hit)
    instead of loading — used by --sana_cond_dropout y_buffer, whose parameter
    is attached to the backbone only after this call, so a strict load would
    otherwise reject it as an unexpected key.
    """
    from safetensors.torch import load_file, load_model

    if not pop_keys:
        load_model(backbone, checkpoint_path)
        return None
    state = load_file(checkpoint_path)
    found = None
    for key in pop_keys:
        tensor = state.pop(key, None)
        if tensor is not None and found is None:
            found = tensor
    backbone.load_state_dict(state, strict=True)
    return found


def _load_y_embedding_sidecar(adapter_path: str) -> Optional[torch.Tensor]:
    """Find a SANA y_embedding buffer alongside a resumed LoRA: the sidecar
    file in an adapter directory (save_diffusers_lora), the file itself if a
    .safetensors path was given directly, or nothing."""
    from safetensors.torch import load_file

    candidates = []
    if os.path.isfile(adapter_path):
        candidates.append(adapter_path)
        candidates.append(os.path.join(os.path.dirname(adapter_path),
                                       Y_EMBEDDING_SIDECAR))
    else:
        candidates.append(os.path.join(adapter_path, Y_EMBEDDING_SIDECAR))
    for path in candidates:
        if not path.lower().endswith(".safetensors") or not os.path.isfile(path):
            continue
        state = load_file(path)
        for key in Y_EMBEDDING_STATE_KEYS:
            if key in state:
                logging.info(f" * Loaded SANA y_embedding buffer from {path}")
                return state[key]
    return None


# ---------------------------------------------------------------------------
# Savers (driven by spec.save_strategy / spec.lora_target)
# ---------------------------------------------------------------------------

def save_diffusers_model(to_folder: str, model: DiffusersTrainingModel,
                         optimizer: EveryDreamOptimizer, global_step: int,
                         num_samples: int, lora: bool = False) -> None:
    """Save a checkpoint of the trainable backbone (spec.save_strategy
    'backbone_weights_only') plus resume sidecars:

        pipe = <spec.pipeline_class>.from_pretrained(model_id)
        load_model(pipe.transformer, "transformer_gsNNNN.safetensors")

    When *lora* is True only the LoRA adapter weights are saved instead.
    """
    if lora:
        save_diffusers_lora(model=model, save_path=to_folder)
        return

    if model.spec.save_strategy != "backbone_weights_only":
        raise NotImplementedError(
            f"save_strategy {model.spec.save_strategy!r} is not implemented"
        )

    from safetensors.torch import save_file

    os.makedirs(to_folder, exist_ok=True)
    backbone_attr = model.spec.backbone_attr

    weights_path = os.path.join(
        to_folder, f"{backbone_attr}_gs{global_step:05}_n{num_samples:05}.safetensors"
    )
    logging.info(f" * Saving backbone checkpoint to {weights_path}")
    _sd = model.backbone.state_dict()
    save_file(_sd, weights_path)
    del _sd

    if optimizer is not None:
        logging.info(f" Saving optimizer state to {to_folder}")
        optimizer.save(to_folder)

    if model.self_flow_proj_head is not None:
        proj_head_path = os.path.join(to_folder, "self_flow_proj_head.pt")
        logging.info(f" * Saving Self-Flow projection head to {proj_head_path}")
        _sd = model.self_flow_proj_head.state_dict()
        torch.save(_sd, proj_head_path)
        del _sd

    # ── Main EMA sidecar (separate from self-flow EMA above) ──────────────
    if model.backbone_ema is not None:
        ema_path = os.path.join(to_folder, f"{backbone_attr}_ema.safetensors")
        logging.info(f" * Saving EMA backbone to {ema_path}")
        _sd = model.backbone_ema.state_dict()
        safetensors.torch.save_file(_sd, ema_path)
        del _sd

    if model.ema_working_dir is not None:
        _src = os.path.join(model.ema_working_dir, "transformer_ema.safetensors")
        if os.path.isfile(_src):
            _dst = os.path.join(to_folder, f"{backbone_attr}_ema.safetensors")
            shutil.copy2(_src, _dst)
            logging.info(f" * Copied EMA sidecar (disk-offload): {os.path.basename(_dst)}")

    _write_model_id(to_folder, model)


def _resolve_trainable_adapter(model: DiffusersTrainingModel) -> str:
    """The adapter whose weights are saved: ALWAYS the trainable 'default'
    (NEVER the frozen 'training_adapter')."""
    names = list(model.backbone.peft_config.keys())
    if "training_adapter" in names and len(names) == 1:
        raise RuntimeError(
            "Only the frozen training_adapter is attached — a trainable 'default' "
            "adapter should exist whenever LoRA weights are saved."
        )
    if "default" in names:
        return "default"
    logging.warning(f" * No 'default' adapter found among {names} — saving {names[0]!r}")
    return names[0]


def save_diffusers_lora(model: DiffusersTrainingModel, save_path: str) -> None:
    """Save ONLY the trainable LoRA adapter (diffusers-format safetensors) so
    downstream consumers (diffusers-ui, comfy) load it via
    load_lora_weights(); plus model_id.txt and the LoRA EMA export.

    The frozen 'training_adapter' is always excluded from saves."""
    if not hasattr(model.backbone, "peft_config"):
        logging.warning("No LoRA adapters found on backbone — skipping LoRA save")
        return

    os.makedirs(save_path, exist_ok=True)
    logging.info(f" * Saving LoRA adapter to {save_path}")

    from peft.utils import get_peft_model_state_dict
    from diffusers.utils import convert_state_dict_to_diffusers

    adapter_name = _resolve_trainable_adapter(model)
    backbone_lora_layers = convert_state_dict_to_diffusers(
        get_peft_model_state_dict(model.backbone, adapter_name=adapter_name)
    )

    model.build_inference_pipeline().save_lora_weights(
        save_directory=save_path,
        transformer_lora_layers=backbone_lora_layers,
    )

    _write_model_id(save_path, model)

    # ── SANA y_buffer sidecar ────────────────────────────────────────────────
    # A LoRA-only save carries no backbone weights, but the trained SANA null
    # buffer IS backbone state: persist it so lora_resume restores parity
    # drops instead of silently re-seeding from ''.
    y_param = getattr(model.backbone, Y_EMBEDDING_PARAM, None)
    if isinstance(y_param, torch.nn.Parameter):
        from safetensors.torch import save_file as _save_file
        sidecar = os.path.join(save_path, Y_EMBEDDING_SIDECAR)
        logging.info(f" * Saving SANA y_embedding buffer to {sidecar}")
        _save_file({Y_EMBEDDING_PARAM: y_param.detach().cpu().contiguous()}, sidecar)

    # ── LoRA EMA export + sidecar ────────────────────────────────────────────
    if getattr(model, "lora_ema", None) is not None:
        from core.lora import build_ema_lora_layers, save_lora_ema_sidecar

        logging.info(f" * Saving LoRA EMA to {save_path}")
        ema_layers = build_ema_lora_layers(
            model.backbone, model.lora_ema[model.spec.backbone_attr],
            adapter_name=adapter_name,
        )
        model.build_inference_pipeline().save_lora_weights(
            save_directory=save_path,
            transformer_lora_layers=ema_layers,
            weight_name="pytorch_lora_weights_ema.safetensors",
        )
        save_lora_ema_sidecar(model, save_path)


def _write_model_id(folder: str, model: DiffusersTrainingModel) -> None:
    model_id_path = os.path.join(folder, "model_id.txt")
    with open(model_id_path, "w") as f:
        f.write(model.model_id)


# ---------------------------------------------------------------------------
# Self-flow forward patches (per forward_adapter; SANA is the first entry)
# ---------------------------------------------------------------------------

def _inject_self_flow_sana(model: DiffusersTrainingModel, pipe):
    import types
    from core.self_flow import SelfFlowMLPProjectionHead

    # Teacher IS the main EMA — no separate deepcopy needed.
    backbone = model.backbone

    # Initialize Projection Head (SANA 1.6B hidden size is 2240)
    embed_dim = getattr(backbone.config, 'hidden_size', 2240)
    model.self_flow_proj_head = SelfFlowMLPProjectionHead(
        in_channels=embed_dim,
        hidden_channels=embed_dim,
        out_channels=embed_dim
    ).to(device=pipe.device, dtype=pipe.dtype)

    # 3. Monkey-Patch SANA for Dual-Timestep (B, N) support
    def patch_sana_for_self_flow(transformer):
        # ---------------------------------------------------------
        # Patch 1: The Time Embedder
        # ---------------------------------------------------------
        old_te_forward = transformer.time_embed.forward

        def new_te_forward(self, timestep, *args, **kwargs):
            if timestep.ndim == 2:
                B, N = timestep.shape
                t_flat = timestep.reshape(-1)

                if 'batch_size' in kwargs:
                    kwargs['batch_size'] = B * N

                out_t, emb_t = old_te_forward(t_flat, *args, **kwargs)

                if out_t is not None:
                    out_t = out_t.reshape(B, N, *out_t.shape[1:])
                    # Wrap out_t in the magic subclass to protect the transformer blocks
                    out_t = out_t.as_subclass(BypassSanaBlockTensor)

                if emb_t is not None:
                    # Keep as standard tensor for norm_out
                    emb_t = emb_t.reshape(B, N, *emb_t.shape[1:])

                return out_t, emb_t

            return old_te_forward(timestep, *args, **kwargs)

        transformer.time_embed.forward = types.MethodType(new_te_forward, transformer.time_embed)

        # ---------------------------------------------------------
        # Patch 2: The Final norm_out block (No Flattening!)
        # ---------------------------------------------------------
        if hasattr(transformer, 'norm_out') and transformer.norm_out is not None:
            old_norm_out_fwd = transformer.norm_out.forward

            def new_norm_out_fwd(self, hidden_states, temb, scale_shift_table, *args, **kwargs):
                if temb.ndim == 3:  # (B, N, D)
                    # scale_shift_table is shape (2, D).
                    # We pull out the shift/scale biases and add them to temb safely.
                    # PyTorch will perfectly broadcast (D) + (B, N, D) -> (B, N, D)
                    shift = scale_shift_table[0] + temb.to(scale_shift_table.device)
                    scale = scale_shift_table[1] + temb.to(scale_shift_table.device)

                    # Apply the final layer norm
                    hidden_states = self.norm(hidden_states)

                    # Element-wise modulation (No crazy broadcasting OOM!)
                    hidden_states = hidden_states * (1 + scale) + shift
                    return hidden_states

                return old_norm_out_fwd(hidden_states, temb, scale_shift_table, *args, **kwargs)

            transformer.norm_out.forward = types.MethodType(new_norm_out_fwd, transformer.norm_out)

    # Apply patch
    patch_sana_for_self_flow(backbone)


# Create a magical Tensor subclass to bypass hardcoded unsqueezes
class BypassSanaBlockTensor(torch.Tensor):
    @classmethod
    def __torch_function__(cls, func, types, args=(), kwargs=None):
        if kwargs is None: kwargs = {}

        # A. Intercept reshape() for the block's inline modulation
        if func.__name__ in ('reshape', 'view'):
            shape_args = args[1:] if len(args) > 1 else (kwargs.get('shape') or kwargs.get('size', ()))
            if len(shape_args) == 1 and isinstance(shape_args[0], (tuple, list, torch.Size)):
                shape_args = shape_args[0]

            # Intercept SANA's hardcoded: timestep.reshape(batch_size, 6, -1)
            if len(shape_args) == 3 and shape_args[1] == 6 and shape_args[2] == -1:
                if args[0].ndim == 3:  # (B, N, 6*D)
                    B, N, _ = args[0].shape
                    new_shape = (B, N, 6, -1)
                    ret = super().__torch_function__(func, types, (args[0], *new_shape), kwargs)
                    return ret.as_subclass(cls)

        # B. Intercept chunk() for the block's inline scale_shift
        if func.__name__ in ('chunk', 'split'):
            dim = kwargs.get('dim', args[2] if len(args) > 2 else 0)
            chunks = kwargs.get('chunks', args[1] if len(args) > 1 else 1)

            # ONLY intercept SANA's specific chunk(6, dim=1) for the timestep modulation!
            # This ensures we don't break the GLU's chunk(2) inside the feed-forward layer.
            if chunks == 6 and dim == 1 and args[0].ndim == 4:
                if 'dim' in kwargs:
                    kwargs['dim'] = 2
                else:
                    l_args = list(args)
                    if len(l_args) > 2:
                        l_args[2] = 2
                    else:
                        l_args.append(2)
                    args = tuple(l_args)

                ret = super().__torch_function__(func, types, args, kwargs)

                # IMPORTANT: Strip the subclass! Once chunking is done, the block
                # operates on standard (B, N, D) tensors safely without interference.
                return tuple(r.squeeze(2).as_subclass(torch.Tensor) for r in ret)

        # C. Fallback for math operations
        ret = super().__torch_function__(func, types, args, kwargs)
        if isinstance(ret, torch.Tensor) and func.__name__ not in ('size', 'shape', 'ndim', 'dim', '__repr__',
                                                                   '__str__', 'squeeze', 'chunk', 'split'):
            return ret.as_subclass(cls)

        return ret


#: forward_adapter → self-flow injector; bases without an entry raise a clear
#: ValueError when --self_flow_p is requested (capability check comes first).
_SELF_FLOW_INJECTORS = {
    "sana": _inject_self_flow_sana,
}


def _try_load_self_flow_state(model: DiffusersTrainingModel, checkpoint_folder: str) -> None:
    """
    Attempts to load the Self-Flow projection head from a checkpoint folder.
    Teacher weights are now the main EMA — no separate loading needed.
    """
    proj_head_path = os.path.join(checkpoint_folder, "self_flow_proj_head.pt")

    if os.path.exists(proj_head_path):
        logging.info(f" * Loading Self-Flow projection head from {proj_head_path}")
        model.self_flow_proj_head.load_state_dict(torch.load(proj_head_path))
    else:
        logging.warning(f"Self-Flow projection head checkpoint not found at {proj_head_path}. Continuing without it.")
