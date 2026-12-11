"""Declarative registry of trainable modern-diffusers model bases.

One frozen ``TrainBaseSpec`` entry per base owns everything that used to be
hardcoded across ``train_sana.py`` / ``model/sana_training_model.py``:
detection rules, loader configuration (pipeline/backbone/VAE classes, dtype
policy, quantization component lists), latent geometry, conditioning, loss
defaults, and LoRA/save configuration.

The target invariant (COMMON_BASE_NOTES.md §1, applied to ED2 per §8):

> Adding a new trainable modern diffusers base = ONE ``TRAIN_BASE_SPECS``
> entry here (+ entries in the dispatch tables in core/conditioning.py,
> core/latents.py, core/loss_diffusers.py ONLY if its conditioning /
> latent-norm / forward API is non-standard) + a zero-download test fixture.
> No edits to train_diffusers.py, the loader, offload, or sample generation.

Ordering matters: ``TRAIN_BASE_SPECS`` is deliberately ordered **newest /
most-specific first** so name-pattern detection can never swallow a specific
base with a generic one (``sana-video`` must be checked before the plain
``sana`` ``"sana"`` substring pattern).

No ``torch`` import at module load: dtypes are plain strings mapped to torch
dtypes by ``model.dtype_utils.resolve_dtype()`` at load time, keeping this
module pure-Python so unit tests and CLI validation stay fast and torch-free.

Design constraints (bead EveryDream2trainer-s6t.1):
- Training-schedule settings (batch size, nibbles, EMA decay, gradient
  checkpointing, optimizer config) do NOT belong here — the spec describes
  the *model*, not the *schedule*.
- ``trust_remote_code`` is NOT a spec field: it is an explicit CLI/config
  opt-in owned by the loader.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from typing import Literal


@dataclass(frozen=True)
class TrainCapabilities:
    """Behaviour knobs the training pipeline consults instead of
    ``hasattr(model, ...)`` sniffing. ``quantization_infer`` means it is safe
    to quantize the base's frozen inference-only components (text encoder);
    ``quantization_trainable`` means the *trainable backbone* may be
    quantized (QLoRA) — kept separate because quantized trainable weights
    change optimizer-state behaviour (COMMON_BASE_NOTES.md §8.5)."""

    lora_trainable: bool
    te_trainable: bool             # text encoder may be trained (LoRA/full)
    flow_matching: bool
    self_flow_ok: bool
    dpo_ok: bool
    teacher_distill_ok: bool
    quantization_infer: bool
    quantization_trainable: bool = False


@dataclass(frozen=True)
class TrainBaseSpec:
    """Single declarative source of truth for one trainable base.

    Required fields are declared first (dataclass constraint); they follow
    the four logical groups of the epic design brief: identity/detection,
    loader config, latent/conditioning/loss config, and LoRA/save config."""

    # ── identity ──────────────────────────────────────────────────────
    id: str                                        # canonical key, e.g. "sana-video"
    label: str                                     # human-readable name

    # ── loader config ────────────────────────────────────────────────
    pipeline_class: str                            # diffusers class, e.g. "SanaVideoPipeline"
    backbone_class: str                            # e.g. "SanaVideoTransformer3DModel"
    vae_class: str                                 # e.g. "AutoencoderKLWan"
    dtype_policy: str | dict[str, str]             # dtype name(s); resolved by dtype_utils.resolve_dtype
    quantize_infer: tuple[str, ...]                # frozen inference-only components safe for int8/int4 — NEVER "vae"
    quantize_trainable: tuple[str, ...]            # backbone components QLoRA may quantize (empty = QLoRA unsupported)
    backbone_attr: str = "transformer"             # pipeline/component attr of the trained backbone

    # ── latent, geometry, conditioning, loss config ──────────────────
    resolution_step: int = 32                      # dims/buckets snap to multiples of this (replaces vae_resize_factor=32)
    latent_channels: int = 32                      # VAE latent channel count
    latent_norm_kind: Literal["scaling_factor", "shift_scale", "wan_channel_norm"] = "scaling_factor"
    default_latent_sample: Literal["sample", "mode"] = "sample"
    conditioning_kind: str = "gemma_chi"           # key into core/conditioning.py dispatch table
    default_max_sequence_length: int = 300
    forward_adapter: str = "sana"                  # key into the transformer-forward table

    # ── LoRA & save config ───────────────────────────────────────────
    lora_targets: dict[str, tuple[str, ...]] = field(default_factory=dict)  # e.g. {"backbone": ("to_q", ...)}
    capabilities: TrainCapabilities = TrainCapabilities(
        lora_trainable=True, te_trainable=False, flow_matching=True,
        self_flow_ok=False, dpo_ok=False, teacher_distill_ok=False,
        quantization_infer=False, quantization_trainable=False,
    )

    # ── identity & detection (specificity: file > class > name) ──────
    class_names: tuple[str, ...] = ()              # model_index.json["_class_name"] matches
    file_signatures: tuple[str, ...] = ()          # file(s) that must exist in a local pipeline dir
    name_patterns: tuple[str, ...] = ()            # lowercased-substring fallback on repo ID / dir name
    checkpoint_markers: tuple[str, ...] = ("model_id.txt",)      # findlast markers (full-weight ckpt)
    lora_markers: tuple[str, ...] = ("pytorch_lora_weights.safetensors", "model_id.txt")  # findlast markers (LoRA dir)

    # ── loader config (optional knobs) ───────────────────────────────
    custom_pipeline: str | None = None             # remote-code pipeline module name; opt-in gate lives in the loader
    reinit_scheduler: bool = False                 # rebuild scheduler from its config after load
    default_vae_tiling: bool = True                # best-effort VAE tiling unless explicitly disabled
    load_error_hint: str | None = None             # extra guidance appended to every load failure
    prequant_te_fallback: str | None = None        # canonical HF repo whose text_encoder is used when the checkpoint repo arrives MLX-affine pre-quantized (bd 8pz v1: that repo's text_encoder/*.safetensors hold quant triples transformers cannot ingest; v2 retires this)

    # ── latent/loss config (optional knobs) ──────────────────────────
    is_video: bool = False
    prediction_target: Literal["flow_velocity", "epsilon", "v_prediction"] = "flow_velocity"
    default_flow_shift: float | None = None        # training flow-shift default (None = scheduler config's own)

    # ── LoRA & save config (optional knobs) ──────────────────────────
    lora_target: Literal["pipeline", "transformer"] = "pipeline"  # where adapters are injected
    lora_key_format: Literal["diffusers"] = "diffusers"           # producer-side key format of saved adapters
    save_strategy: Literal["backbone_weights_only"] = "backbone_weights_only"


# Ordered newest / most-specific first — see module docstring. sana-video MUST
# precede sana: every sana-video repo name also contains the plain "sana"
# pattern, so a reversed dict order would mis-detect video repos as image.
TRAIN_BASE_SPECS: dict[str, TrainBaseSpec] = {
    # ── Z-Image (Tongyi-MAI/Z-Image, /Z-Image-Turbo) ────────────────────
    # 6.15B S3-DiT (config: dim 3840, 30 layers + 2 refiners, in_channels 16,
    # patch 2) + Qwen3-4B encoder + the FLUX VAE (f8, 16 latent channels).
    # Non-standard on BOTH seams, which is why it owns table entries instead of
    # the generic ones (verified against diffusers 0.42.1):
    #   * forward — `ZImageTransformer2DModel(x, t, cap_feats)` takes per-image
    #     LISTS, is fed the reversed flow time (1 − σ), and predicts the
    #     NEGATED velocity → core/loss_diffusers.py::_forward_zimage;
    #   * conditioning — `ZImagePipeline._encode_prompt` applies the Qwen chat
    #     template with enable_thinking, reads hidden_states[-2], and returns
    #     UNPADDED per-prompt tensors → core/conditioning.py::_encode_zimage.
    # Train Turbo via the frozen Ostris de-distillation adapter
    # (--training_adapter ostris/zimage_turbo_training_adapter) so the 8-9 step
    # distillation survives fine-tuning (bd s6t.6).
    "zimage": TrainBaseSpec(
        id="zimage",
        label="Z-Image",
        class_names=("ZImagePipeline",),
        name_patterns=("z-image", "zimage", "z_image"),
        pipeline_class="ZImagePipeline",
        backbone_class="ZImageTransformer2DModel",
        vae_class="AutoencoderKL",
        # The public repo ships the transformer in FP32 (24.6 GB); a bf16 load
        # halves that, and --backbone_quantization int8/int4 goes further.
        dtype_policy="bfloat16",
        quantize_infer=("text_encoder",),
        quantize_trainable=("transformer",),
        resolution_step=16,                   # vae f8 × DiT patch 2
        latent_channels=16,
        latent_norm_kind="shift_scale",       # FLUX VAE: (z − 0.1159) × 0.3611
        default_latent_sample="sample",
        conditioning_kind="zimage",
        default_max_sequence_length=512,      # ZImagePipeline.encode_prompt default
        forward_adapter="zimage",
        lora_targets={"backbone": ("to_q", "to_k", "to_v", "to_out.0")},
        capabilities=TrainCapabilities(
            lora_trainable=True, te_trainable=False, flow_matching=True,
            self_flow_ok=False, dpo_ok=True, teacher_distill_ok=True,
            quantization_infer=True, quantization_trainable=True,
        ),
        load_error_hint=(
            "ZImagePipeline needs diffusers >= 0.42; the checkpoint is a 24.6 GB "
            "fp32 transformer + 8 GB Qwen3-4B encoder, so allow ~32 GB system RAM "
            "during the quantized load."
        ),
        # A pre-quantized MLX-affine repo (mzbac/Z-Image-Turbo-8bit) stores its
        # transformer as U32-packed int8/group-32 triples under
        # transformer/model-0000N-of-00002.safetensors, with NO diffusers index
        # file — from_pretrained cannot read it, so model/mlx_affine.py does.
        # Its text_encoder triples are quantized the same way but transformers
        # has no ingest hook for them, so v1 takes the encoder from the canonical
        # repo below: the transformer is the ~7 GB saving. See
        # doc/PREQUANT_MLX_AFFINE.md.
        prequant_te_fallback="Tongyi-MAI/Z-Image-Turbo",
    ),
    # ── Krea 2 (krea/Krea-2-Raw) ───────────────────────────────────────
    # ~13.1B single-stream MMDiT (dim 6144, 28 blocks, GQA 48q/12kv heads,
    # SwiGLU 16384, learned output gate) + Qwen3-VL-4B + AutoencoderKLQwenImage
    # (f8, 16 channels, per-channel mean/std — no scaling_factor).
    # Conditioning rides the generic path: Krea2Pipeline.encode_prompt returns
    # (B, N, 12, 2560) + (B, N) mask, which _coerce_encode_prompt_output reads
    # correctly and ConditioningBatch keeps with dim 1 as the sequence axis
    # (4D-safe padding added in s6t.6). The forward does need its own adapter:
    # latents are patch-packed to (B, seq, 64) and the transformer demands
    # explicit position_ids → core/loss_diffusers.py::_forward_krea2.
    # Train RAW only; Turbo is the few-step distillate (its LoRA transfers).
    # Attention-only targets match the sana rows; a wider adapter can add
    # "attn.to_gate" and "ff.gate"/"ff.up"/"ff.down" — never bare "gate", which
    # PEFT's endswith matching would also hit attn.to_gate.
    "krea2": TrainBaseSpec(
        id="krea2",
        label="Krea 2",
        class_names=("Krea2Pipeline",),
        name_patterns=("krea2", "krea-2"),
        pipeline_class="Krea2Pipeline",
        backbone_class="Krea2Transformer2DModel",
        vae_class="AutoencoderKLQwenImage",
        # VAE stays fp32 as shipped: the Qwen-Image decoder is bf16-sensitive
        # (same reasoning as sana-video's --sana_video_vae_dtype fp32 opt-in).
        # Costs 0.5 GB, and --offload_vae moves it out between validations.
        dtype_policy={"default": "bfloat16", "vae": "float32"},
        quantize_infer=("text_encoder",),
        quantize_trainable=("transformer",),
        resolution_step=16,                   # vae f8 × DiT patch 2
        latent_channels=16,
        latent_norm_kind="qwen_channel_norm",
        default_latent_sample="sample",
        conditioning_kind="pipeline_encode_prompt",
        default_max_sequence_length=512,      # Krea2Pipeline.encode_prompt default
        forward_adapter="krea2",
        lora_targets={"backbone": ("to_q", "to_k", "to_v", "to_out.0")},
        capabilities=TrainCapabilities(
            lora_trainable=True, te_trainable=False, flow_matching=True,
            self_flow_ok=False, dpo_ok=True, teacher_distill_ok=True,
            quantization_infer=True, quantization_trainable=True,
        ),
        load_error_hint=(
            "krea/Krea-2-* repos are gated behind the Krea Community License: "
            "accept it on https://huggingface.co/krea/Krea-2-Raw and run "
            "`huggingface-cli login` before downloading. Train the RAW weights, "
            "not Krea-2-Turbo. Krea2Pipeline needs diffusers >= 0.42."
        ),
    ),
    # s78 parity: wan channel norm, posterior "mode" latents, flow shift 3.0,
    # bf16 pipeline load with opt-in true-fp32 Wan VAE reload (the fp32 reload
    # is loader behaviour gated on --sana_video_vae_dtype, NOT a dtype_policy
    # dict — a dict would change the shipped bf16 default).
    "sana-video": TrainBaseSpec(
        id="sana-video",
        label="SANA Video",
        class_names=("SanaVideoPipeline",),
        name_patterns=("sana-video", "sana_video", "sanavideo"),
        pipeline_class="SanaVideoPipeline",
        backbone_class="SanaVideoTransformer3DModel",
        vae_class="AutoencoderKLWan",
        dtype_policy="bfloat16",
        quantize_infer=("text_encoder",),
        quantize_trainable=(),
        is_video=True,
        resolution_step=32,
        latent_channels=16,                      # AutoencoderKLWan z_dim
        latent_norm_kind="wan_channel_norm",
        default_latent_sample="mode",
        conditioning_kind="gemma_chi",
        default_max_sequence_length=300,
        default_flow_shift=3.0,
        forward_adapter="sana",
        lora_targets={"backbone": ("to_q", "to_k", "to_v", "to_out.0")},
        capabilities=TrainCapabilities(
            lora_trainable=True, te_trainable=False, flow_matching=True,
            self_flow_ok=False, dpo_ok=True, teacher_distill_ok=True,
            quantization_infer=True, quantization_trainable=False,
        ),
        load_error_hint=(
            "SANA video repos use a Gemma text encoder: accept the license at "
            "https://huggingface.co/google/gemma-2-2b-it and run "
            "`huggingface-cli login`. Sample generation also requires "
            "imageio-ffmpeg (pip install imageio-ffmpeg)."
        ),
    ),
    "sana": TrainBaseSpec(
        id="sana",
        label="SANA",
        class_names=("SanaPipeline",),
        name_patterns=("sana",),
        pipeline_class="SanaPipeline",
        backbone_class="SanaTransformer2DModel",
        vae_class="AutoencoderDC",
        dtype_policy="bfloat16",
        quantize_infer=("text_encoder",),
        quantize_trainable=(),
        resolution_step=32,
        latent_channels=32,                      # dc-ae-f32c32 latent channels
        latent_norm_kind="scaling_factor",
        default_latent_sample="sample",
        conditioning_kind="gemma_chi",
        default_max_sequence_length=300,
        forward_adapter="sana",
        lora_targets={"backbone": ("to_q", "to_k", "to_v", "to_out.0")},
        capabilities=TrainCapabilities(
            lora_trainable=True, te_trainable=False, flow_matching=True,
            self_flow_ok=True, dpo_ok=True, teacher_distill_ok=True,
            quantization_infer=True, quantization_trainable=False,
        ),
        load_error_hint=(
            "SANA repos use a Gemma text encoder: accept the license at "
            "https://huggingface.co/google/gemma-2-2b-it and run "
            "`huggingface-cli login`."
        ),
    ),
}


#: Accepted values for ``--te_quantization`` / ``--backbone_quantization``.
#:
#: The bare ``int8``/``int4`` spellings are the original bitsandbytes vocabulary
#: (bd s6t.2) and keep working unchanged; ``bnb_*`` is the explicit spelling of the
#: same thing. ``torchao_*`` selects TorchAO weight-only configs, which differ from
#: bnb in two ways that matter to a trainer: they run real int8/fp8 GEMMs instead
#: of dequantizing per matmul, and they are the format pre-quantized community
#: repos ship in (e.g. mzbac/Z-Image-Turbo-8bit). Verified trainable — finite LoRA
#: gradients through the frozen base — for ``torchao_int8`` and ``torchao_fp8`` on
#: torchao 0.18 / CUDA sm_120. ``torchao_int4`` needs Meta's ``mslk`` kernels and
#: fails at load without them.
VALID_QUANT_MODES: tuple[str, ...] = (
    "none",
    "int8", "int4",
    "bnb_int8", "bnb_int4",
    "torchao_int8", "torchao_int4", "torchao_fp8",
)

#: Which widths each backend implements, so ``quant_backend`` can reject a typo at
#: argument-parse time rather than deep inside ``from_pretrained``.
_QUANT_BITS: dict[str, tuple[str, ...]] = {
    "bnb": ("int8", "int4"),
    "torchao": ("int8", "int4", "fp8"),
}


def quant_backend(mode: str) -> tuple[str, str]:
    """Split a ``--*_quantization`` value into ``(backend, bits)``.

    ``"none"`` → ``("none", "")``. Unknown modes raise ``ValueError`` listing the
    valid set. Pure string logic, so it lives here: the CLI and the loader share
    one vocabulary without either importing torch (see the module docstring).
    """
    if mode == "none":
        return "none", ""
    if mode in ("int8", "int4"):
        backend, bits = "bnb", mode
    elif mode.startswith("bnb_"):
        backend, bits = "bnb", mode[len("bnb_"):]
    elif mode.startswith("torchao_"):
        backend, bits = "torchao", mode[len("torchao_"):]
    else:
        raise ValueError(
            f"Unknown quantization mode {mode!r} (valid: {', '.join(VALID_QUANT_MODES)})"
        )
    if bits not in _QUANT_BITS[backend]:
        raise ValueError(
            f"Quantization backend {backend!r} does not implement {bits!r} "
            f"(valid for {backend}: {', '.join(_QUANT_BITS[backend])})"
        )
    return backend, bits


def spec_for(base_id: str) -> TrainBaseSpec:
    """Return the spec registered under ``base_id``.

    Unknown ids raise ``KeyError`` listing the known bases — never silently
    fall back to a default base."""
    try:
        return TRAIN_BASE_SPECS[base_id]
    except KeyError:
        raise KeyError(
            f"Unknown model base {base_id!r}: no TrainBaseSpec entry "
            f"(known: {', '.join(TRAIN_BASE_SPECS)})"
        ) from None


def all_base_specs() -> list[TrainBaseSpec]:
    """All specs in specificity order (most-specific first)."""
    return list(TRAIN_BASE_SPECS.values())


def _read_pipeline_class_name(model_dir: str) -> str | None:
    """``model_index.json["_class_name"]`` of a local pipeline dir, or None."""
    index_path = os.path.join(model_dir, "model_index.json")
    if not os.path.isfile(index_path):
        return None
    try:
        with open(index_path, "r", encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, ValueError):
        return None
    class_name = data.get("_class_name")
    return class_name if isinstance(class_name, str) else None


def _prefer(matches: list[TrainBaseSpec], is_video: bool) -> TrainBaseSpec | None:
    """First match in declaration order, with the ``is_video`` hint breaking
    ties toward a video base (never forcing one when the evidence says
    image)."""
    if not matches:
        return None
    if is_video:
        for spec in matches:
            if spec.is_video:
                return spec
    return matches[0]


def detect_base(
    model_id: str,
    *,
    explicit_base: str | None = None,
    is_video: bool = False,
    specs: dict[str, TrainBaseSpec] | None = None,
) -> TrainBaseSpec:
    """Resolve ``model_id`` (HF repo ID or local pipeline dir) to a spec.

    Detection is strictly offline and follows the specificity order
    ``file_signatures`` > ``model_index.json`` class > name patterns
    (COMMON_BASE_NOTES.md §2.2). When several specs match on name, the
    ``is_video`` hint breaks the tie. No silent fallback: no match raises
    ``ValueError`` with the known bases listed.

    ``specs`` overrides the registry (tests / future dynamic registration);
    ``explicit_base`` always short-circuits via :func:`spec_for` semantics.
    """
    if specs is None:
        specs = TRAIN_BASE_SPECS

    if explicit_base is not None:
        try:
            return specs[explicit_base]
        except KeyError:
            raise KeyError(
                f"Unknown model base {explicit_base!r}: no TrainBaseSpec entry "
                f"(known: {', '.join(specs)})"
            ) from None

    if os.path.isdir(model_id):
        for spec in specs.values():
            if spec.file_signatures and all(
                os.path.exists(os.path.join(model_id, sig)) for sig in spec.file_signatures
            ):
                return spec

        class_name = _read_pipeline_class_name(model_id)
        if class_name:
            spec = _prefer(
                [s for s in specs.values() if class_name in s.class_names], is_video
            )
            if spec is not None:
                return spec

    lowered = model_id.lower()
    spec = _prefer(
        [
            s for s in specs.values()
            if any(pattern in lowered for pattern in s.name_patterns)
        ],
        is_video,
    )
    if spec is not None:
        return spec

    raise ValueError(
        f"Could not detect a model base for {model_id!r}: no TrainBaseSpec "
        f"file signature, pipeline class, or name pattern matched. Pass the "
        f"base explicitly (known: {', '.join(specs)})."
    )
