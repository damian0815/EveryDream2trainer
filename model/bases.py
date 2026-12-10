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
