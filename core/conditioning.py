"""Spec-driven text-conditioning dispatch (bd EveryDream2trainer-s6t.3).

Mirrors diffusers-ui ``backend/pipeline/capabilities.py``'s lookup tables: the
base-specific *implementation* of "turn captions into conditioning" lives here,
keyed by ``TrainBaseSpec.conditioning_kind`` — not in the training entry point.
``train_diffusers.py`` stays completely base-agnostic and only calls
:func:`encode_conditioning` / :func:`encode_null_conditioning` plus the
cond-dropout dispatchers (:func:`uses_y_buffer_cond_dropout`,
:func:`apply_y_buffer_cond_dropout`).

Contract of an encoder table entry::

    fn(model, captions: list[str], device, *, slice_size=None) -> ConditioningBatch

``model`` is the container the generic loader returns
(:class:`model.diffusers_training_model.DiffusersTrainingModel`): encoders read
``model.tokenizer`` / ``model.text_encoder`` / ``model.spec`` and, for
pipeline-formatting bases, ``model.build_inference_pipeline()`` — a zero-copy
wrapper around the already-loaded modules, NEVER a second ``from_pretrained``.

Unknown ``conditioning_kind`` values raise ``KeyError`` loudly — a new base
must register an encoder here rather than silently inherit Gemma behaviour.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Callable, Optional, Union

import torch
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# ConditioningBatch — the normalized output of every conditioning encoder
# ---------------------------------------------------------------------------

@dataclass
class ConditioningBatch:
    """One batch of text conditioning, uniform across bases.

    Fields (shapes: B = batch, N = token/sequence length):
        embeds       (B, N, C) prompt embeddings (the DiT's conditioning
                       stream), or (B, N, L, C) for bases that tap L encoder
                       layers per token (Krea 2). Dim 1 is always the sequence
                       axis — that is what cat/trim/pad operate on.
        mask         (B, N)    attention mask (1=keep, 0=pad); None for bases
                               whose transformer needs no mask
        pooled_embeds (B, C)   pooled/clip-style conditioning (SD3/Z-Image-like
                               dual conditioning); None when unused
        extras       named per-sequence tensors that a base's forward adapter
                     needs beyond the above (e.g. Flux ``text_ids``). By
                     contract every value is indexed along dim 0 by batch.
    """

    embeds: torch.Tensor
    mask: Optional[torch.Tensor] = None
    pooled_embeds: Optional[torch.Tensor] = None
    extras: dict[str, torch.Tensor] = field(default_factory=dict)

    # ---- batching helpers ---------------------------------------------------

    def slice(self, indices_or_slice: Union[slice, torch.Tensor, list]) -> "ConditioningBatch":
        """Index every populated field along dim 0 (the nibbler slices batches
        this way; a fancy index or ``slice`` both work)."""
        return ConditioningBatch(
            embeds=self.embeds[indices_or_slice],
            mask=None if self.mask is None else self.mask[indices_or_slice],
            pooled_embeds=(
                None if self.pooled_embeds is None else self.pooled_embeds[indices_or_slice]
            ),
            extras={name: t[indices_or_slice] for name, t in self.extras.items()},
        )

    def to(self, device=None, dtype: Optional[torch.dtype] = None) -> "ConditioningBatch":
        """Move all tensors to *device*; cast *float* tensors to *dtype*
        (masks stay integral regardless)."""
        def _move(t: Optional[torch.Tensor], cast: bool = True) -> Optional[torch.Tensor]:
            if t is None:
                return None
            if device is not None:
                t = t.to(device)
            if cast and dtype is not None and t.is_floating_point():
                t = t.to(dtype)
            return t

        return ConditioningBatch(
            embeds=_move(self.embeds),
            mask=_move(self.mask, cast=False),
            pooled_embeds=_move(self.pooled_embeds),
            extras={name: _move(t) for name, t in self.extras.items()},
        )

    # ---- sequence-length alignment -------------------------------------------

    @staticmethod
    def _pad_seq(t: torch.Tensor, pad: int) -> torch.Tensor:
        """Zero-pad the **sequence axis (dim 1)** of a conditioning tensor.

        Embeds are 3D ``(B, N, C)`` for most bases but 4D ``(B, N, L, C)`` for
        Krea 2, which stacks ``num_text_layers`` tapped encoder states per
        token. A literal ``F.pad(t, (0, 0, 0, pad))`` counts pad-pairs from the
        *last* dim, so on a 4D tensor it would pad the layer axis instead of the
        sequence axis — silently turning ``(B, N, 12, D)`` into
        ``(B, N, 12 + pad, D)``. Deriving the pair list from ``ndim`` keeps one
        code path correct for both layouts (bd s6t.6)."""
        if pad <= 0:
            return t
        if t.ndim < 3:
            raise ValueError(
                f"ConditioningBatch embeds must be at least 3D (B, N, C), got shape {tuple(t.shape)}"
            )
        return F.pad(t, (0, 0) * (t.ndim - 2) + (0, pad))

    @staticmethod
    def _trim_to_actual_length(embeds: torch.Tensor, mask: torch.Tensor):
        """Trim embeds (B, N, C) and mask (B, N) to the longest actual sequence
        length in the batch. Ported verbatim from ``train_sana.py`` (bd s6t.3):
        finds the last non-pad token rather than counting, to be safe against
        hypothetical mask gaps.
        """
        indices = torch.arange(mask.shape[1], device=mask.device).unsqueeze(0)
        max_actual = (indices * mask).max().item() + 1
        if max_actual < embeds.shape[1]:
            embeds = embeds[:, :max_actual, :]
            mask = mask[:, :max_actual]
        return embeds, mask

    @classmethod
    def trim_and_pad_batch(cls, items: list["ConditioningBatch"]) -> "ConditioningBatch":
        """Merge per-image conditioning items into one batch: trim each item's
        sequence to its actual length (when a mask is present), pad every item
        to the batch's max N, concatenate along dim 0.

        Generalizes ``train_sana.py``'s ``_trim_to_actual_length`` +
        ``_pad_to_max_n`` pair used for the JIT embedding-cache paths.
        ``pooled_embeds`` and ``extras`` keep their own widths — only the
        (embeds, mask) sequence axis is trim/padded.
        """
        if not items:
            raise ValueError("trim_and_pad_batch needs at least one ConditioningBatch")

        processed: list[ConditioningBatch] = []
        for it in items:
            embeds, mask = it.embeds, it.mask
            if mask is not None:
                embeds, mask = cls._trim_to_actual_length(embeds, mask)
            processed.append(
                ConditioningBatch(
                    embeds=embeds,
                    mask=mask,
                    pooled_embeds=it.pooled_embeds,
                    extras=dict(it.extras),
                )
            )

        max_n = max(p.embeds.shape[1] for p in processed)
        for p in processed:
            n = p.embeds.shape[1]
            if n < max_n:
                p.embeds = cls._pad_seq(p.embeds, max_n - n)
                if p.mask is not None:
                    p.mask = F.pad(p.mask, (0, max_n - n), value=False)

        return cls.cat(processed)

    @classmethod
    def cat(cls, items: list["ConditioningBatch"]) -> "ConditioningBatch":
        """Concatenate already N-aligned items along dim 0 (pads embeds/mask to
        the max N when encoder chunks disagree)."""
        if not items:
            raise ValueError("cat needs at least one ConditioningBatch")

        max_n = max(p.embeds.shape[1] for p in items)
        parts: list[ConditioningBatch] = []
        for p in items:
            embeds, mask = p.embeds, p.mask
            if embeds.shape[1] < max_n:
                pad = max_n - embeds.shape[1]
                embeds = cls._pad_seq(embeds, pad)
                if mask is not None:
                    mask = F.pad(mask, (0, pad), value=False)
            parts.append(
                ConditioningBatch(embeds=embeds, mask=mask,
                                  pooled_embeds=p.pooled_embeds, extras=dict(p.extras))
            )

        embeds = torch.cat([p.embeds for p in parts], dim=0)
        mask = None if parts[0].mask is None else torch.cat([p.mask for p in parts], dim=0)
        pooled = (
            None if parts[0].pooled_embeds is None
            else torch.cat([p.pooled_embeds for p in parts], dim=0)
        )
        extras: dict[str, torch.Tensor] = {}
        for name in parts[0].extras:
            if any(name not in p.extras for p in parts):
                raise ValueError(f"extras key {name!r} is not present on every batch item")
            extras[name] = torch.cat([p.extras[name] for p in parts], dim=0)
        return cls(embeds=embeds, mask=mask, pooled_embeds=pooled, extras=extras)

    # ---- classifier-free guidance dropout --------------------------------------

    def apply_cond_dropout(self, cd_mask: torch.Tensor,
                           null_cond: "ConditioningBatch") -> "ConditioningBatch":
        """Replace rows flagged in ``cd_mask`` (B, bool) with the null
        conditioning, padding the null sequence to this batch's N with
        mask=False (exactly what train_sana.py did inline before s6t.3).
        Mutates and returns self."""
        n_dropped = int(cd_mask.sum().item())
        if n_dropped == 0:
            return self

        null_embeds, null_mask = null_cond.embeds, null_cond.mask
        pad_n = self.embeds.shape[1] - null_embeds.shape[1]
        if pad_n > 0:
            null_embeds = ConditioningBatch._pad_seq(null_embeds, pad_n)
            if null_mask is not None:
                null_mask = F.pad(null_mask, (0, pad_n), value=False)

        # expand over the dropped rows only: null_embeds is (1, N, C) or (1, N, L, C),
        # so the leading 1 is the only axis being multiplied out.
        self.embeds[cd_mask] = null_embeds.expand((n_dropped,) + (-1,) * (null_embeds.ndim - 1))
        if self.mask is not None and null_mask is not None:
            self.mask[cd_mask] = null_mask.expand(n_dropped, -1)
        return self

    # ---- safetensors disk-cache (de)serialization ---------------------------------

    def to_tensor_dict(self) -> dict[str, torch.Tensor]:
        """Flatten to a safetensors-ready ``{key: tensor}`` mapping.

        Key layout (consumed by train_diffusers.py's embedding cache):
        ``'embeds'`` (always), ``'mask'`` / ``'pooled_embeds'`` (only when
        present), ``'extra.<name>'`` for every extras entry.
        """
        tensors = {"embeds": self.embeds.contiguous()}
        if self.mask is not None:
            tensors["mask"] = self.mask.contiguous()
        if self.pooled_embeds is not None:
            tensors["pooled_embeds"] = self.pooled_embeds.contiguous()
        for name, t in self.extras.items():
            tensors[f"extra.{name}"] = t.contiguous()
        return tensors

    @classmethod
    def from_tensor_dict(cls, tensors: dict[str, torch.Tensor]) -> "ConditioningBatch":
        """Inverse of :meth:`to_tensor_dict` (round-trips through
        ``safetensors.torch.load_file``)."""
        if "embeds" not in tensors:
            raise KeyError(
                "ConditioningBatch tensor dict requires an 'embeds' key "
                f"(got: {', '.join(sorted(tensors)) or 'nothing'})"
            )
        extras = {
            key[len("extra."):]: t
            for key, t in tensors.items() if key.startswith("extra.")
        }
        return cls(
            embeds=tensors["embeds"],
            mask=tensors.get("mask"),
            pooled_embeds=tensors.get("pooled_embeds"),
            extras=extras,
        )


# ---------------------------------------------------------------------------
# Encoder implementations (one per conditioning_kind)
# ---------------------------------------------------------------------------

def _resolve_max_sequence_length(model, override: Optional[int]) -> int:
    """Explicit arg > model slot (set by the loader from --max_sequence_length)
    > spec default."""
    if override:
        return override
    return (getattr(model, "max_sequence_length", None)
            or model.spec.default_max_sequence_length)


def _encode_gemma_chi(model, captions: list[str], device,
                      *, slice_size: int = None,
                      max_sequence_length: int = None, **_unused) -> ConditioningBatch:
    """SANA's Gemma path: preserves the exact lowercase + complex_human_
    instruction + token-budget behavior of ``encode_prompts`` (bd s78 parity).
    """
    from model.sana_text_encoder import encode_prompts

    embeds, mask = encode_prompts(
        model.tokenizer,
        model.text_encoder,
        list(captions),
        device,
        max_sequence_length=_resolve_max_sequence_length(model, max_sequence_length),
        complex_human_instruction=getattr(model, "complex_human_instruction", None) or None,
        dtype=model.dtype,
        slice_size=slice_size,
    )
    return ConditioningBatch(embeds=embeds, mask=mask)


def _coerce_encode_prompt_output(result: Any) -> ConditioningBatch:
    """Normalize the wildly varying ``Pipeline.encode_prompt`` return shapes
    into a ConditioningBatch:

    - tensor                     -> embeds only
    - tuple/list                 -> (embeds, maybe mask, maybe pooled)
    - dict                       - prompt_embeds / prompt_attention_mask /
                                   pooled_prompt_embeds keys; any other tensor
                                   key survives as an extras entry

    A second tuple element only counts as an attention mask when it is a 2D
    tensor shaped like the embeds' (B, N) — that rejects e.g. Flux's float
    ``(B, N, 2)`` text_ids while keeping real masks.
    """
    if isinstance(result, dict):
        known = ("prompt_embeds", "prompt_attention_mask", "pooled_prompt_embeds")
        return ConditioningBatch(
            embeds=result["prompt_embeds"],
            mask=result.get("prompt_attention_mask"),
            pooled_embeds=result.get("pooled_prompt_embeds"),
            extras={k: v for k, v in result.items()
                    if k not in known and isinstance(v, torch.Tensor)},
        )
    if isinstance(result, torch.Tensor):
        return ConditioningBatch(embeds=result)
    if isinstance(result, (tuple, list)):
        embeds = result[0]
        mask = None
        if len(result) >= 2 and isinstance(result[1], torch.Tensor):
            candidate = result[1]
            if candidate.ndim == 2 and tuple(candidate.shape) == tuple(embeds.shape[:2]):
                mask = candidate
        pooled = None
        if len(result) >= 3 and isinstance(result[2], torch.Tensor):
            pooled = result[2]
        return ConditioningBatch(embeds=embeds, mask=mask, pooled_embeds=pooled)
    raise TypeError(
        f"encode_prompt returned an unsupported type {type(result).__name__!r}"
    )


def _encode_via_tokenizer_text_encoder(model, captions: list[str], device,
                                       max_sequence_length: int) -> ConditioningBatch:
    """Fallback for pipelines without ``encode_prompt``: plain tokenize +
    forward the text encoder, using the tokenizer's attention mask."""
    if getattr(model, "tokenizer", None) is None or getattr(model, "text_encoder", None) is None:
        raise RuntimeError(
            f"Base {model.spec.id!r} conditioning_kind 'pipeline_encode_prompt': the "
            "pipeline has no encode_prompt() and the model exposes no tokenizer/"
            "text_encoder fallback — register a custom conditioning encoder."
        )
    text_inputs = model.tokenizer(
        list(captions),
        padding=True,
        truncation=True,
        max_length=max_sequence_length,
        add_special_tokens=True,
        return_tensors="pt",
    )
    input_ids = text_inputs.input_ids.to(device)
    attention_mask = text_inputs.attention_mask.to(device)
    encoder_out = model.text_encoder(input_ids, attention_mask=attention_mask)
    embeds = getattr(encoder_out, "last_hidden_state", None)
    if embeds is None:
        embeds = encoder_out[0]
    return ConditioningBatch(embeds=embeds, mask=attention_mask)


def _encode_pipeline_prompt(model, captions: list[str], device,
                            *, slice_size: int = None,
                            max_sequence_length: int = None,
                            dtype: Optional[torch.dtype] = None,
                            **_unused) -> ConditioningBatch:
    """Modern-diffusers default path: let the pipeline format and encode its
    own prompts (``pipe.encode_prompt``) so Z-Image / Krea2 / FLUX work with
    zero per-base code.

    The pipeline comes from ``model.build_inference_pipeline()`` — a zero-copy
    Python wrapper around the already-loaded components. It must NEVER be
    re-downloaded or rebuilt here.
    """
    pipe = model.build_inference_pipeline()
    max_seq = _resolve_max_sequence_length(model, max_sequence_length)
    out_dtype = dtype if dtype is not None else getattr(model, "dtype", None)

    step = slice_size or len(captions)
    batches: list[ConditioningBatch] = []
    for start in range(0, len(captions), max(step, 1)):
        chunk = list(captions[start:start + step])
        if hasattr(pipe, "encode_prompt") and callable(pipe.encode_prompt):
            batch = _coerce_encode_prompt_output(
                pipe.encode_prompt(chunk, device=device, max_sequence_length=max_seq)
            )
        else:
            batch = _encode_via_tokenizer_text_encoder(model, chunk, device, max_seq)
        batch = batch.to(device=device, dtype=out_dtype)
        batches.append(batch)

    # Bases whose positional tuple carries extra streams (e.g. Flux text_ids)
    # are "non-standard conditioning API" per the epic invariant: they get
    # their own _CONDITIONING_ENCODER_FNS entry that fills ConditioningBatch.
    # extras — the generic path never silently re-derives them.
    return ConditioningBatch.cat(batches)


def _ragged_to_batch(items: list[torch.Tensor]) -> ConditioningBatch:
    """Pad a list of unpadded ``(N_i, C)`` embeddings into one
    ``(B, max_N, C)`` batch with a trailing-pad ``(B, max_N)`` mask.

    The inverse of what the base's forward adapter does before calling its
    transformer — conditioning stays a plain tensor so it keeps working with
    the nibbler's dim-0 slicing and the safetensors embedding cache.
    """
    if not items:
        raise ValueError("_ragged_to_batch needs at least one embedding tensor")
    if any(t.ndim != 2 for t in items):
        raise ValueError(
            "Z-Image prompt embeddings must be 2D (tokens, channels); got "
            + ", ".join(str(tuple(t.shape)) for t in items[:3])
        )
    max_n = max(t.shape[0] for t in items)
    embeds = torch.zeros(len(items), max_n, items[0].shape[1],
                         dtype=items[0].dtype, device=items[0].device)
    mask = torch.zeros(len(items), max_n, dtype=torch.long, device=items[0].device)
    for row, tensor in enumerate(items):
        embeds[row, :tensor.shape[0]] = tensor
        mask[row, :tensor.shape[0]] = 1
    return ConditioningBatch(embeds=embeds, mask=mask)


def _encode_zimage(model, captions: list[str], device,
                    *, slice_size: int = None,
                    max_sequence_length: int = None,
                    dtype: Optional[torch.dtype] = None,
                    **_unused) -> ConditioningBatch:
    """Z-Image conditioning: Qwen3 prompt formatting the generic
    ``pipeline_encode_prompt`` path cannot express.

    ``ZImagePipeline._encode_prompt`` (verified against diffusers 0.42.1) does
    three things no other base does: applies the Qwen chat template with
    ``enable_thinking=True``, reads ``hidden_states[-2]`` instead of the last
    layer, and returns a **list** of per-prompt tensors with the padding
    stripped. So it gets its own encoder entry: same formatting, but re-padded
    into the standard ``(B, N, C)`` + mask layout, and the ``zimage`` forward
    adapter (core/loss_diffusers.py) un-pads it again before handing the list
    to ``ZImageTransformer2DModel``.
    """
    pipe = model.build_inference_pipeline()
    max_seq = _resolve_max_sequence_length(model, max_sequence_length)
    out_dtype = dtype if dtype is not None else getattr(model, "dtype", None)

    step = slice_size or len(captions)
    batches: list[ConditioningBatch] = []
    for start in range(0, len(captions), max(step, 1)):
        chunk = list(captions[start:start + step])
        # do_classifier_free_guidance=False skips the (useless here) negative
        # pass; guidance-free training uses cond-dropout instead.
        prompt_embeds, _ = pipe.encode_prompt(
            chunk,
            device=device,
            do_classifier_free_guidance=False,
            max_sequence_length=max_seq,
        )
        batch = _ragged_to_batch(list(prompt_embeds))
        batches.append(batch.to(device=device, dtype=out_dtype))

    return ConditioningBatch.cat(batches)


# ---------------------------------------------------------------------------
# Dispatch table + public entry points
# ---------------------------------------------------------------------------

#: ``spec.conditioning_kind`` → encoder. Values are plain functions, not
#: objects — hence the ``_FNS`` suffix (bd s6t.3 naming convention).
_CONDITIONING_ENCODER_FNS: dict[str, Callable[..., ConditioningBatch]] = {
    "gemma_chi": _encode_gemma_chi,
    "pipeline_encode_prompt": _encode_pipeline_prompt,
    "zimage": _encode_zimage,
}


def _conditioning_encoder_for(model, kind: Optional[str] = None) -> Callable[..., ConditioningBatch]:
    kind = kind if kind is not None else getattr(getattr(model, "spec", None), "conditioning_kind", None)
    if kind is None:
        raise TypeError(
            f"{type(model).__name__} carries no TrainBaseSpec — the generic "
            "conditioning dispatch only serves spec-driven models "
            "(legacy train.py keeps its own path)."
        )
    try:
        return _CONDITIONING_ENCODER_FNS[kind]
    except KeyError:
        raise KeyError(
            f"Unknown conditioning_kind {kind!r} (known: "
            f"{', '.join(_CONDITIONING_ENCODER_FNS)}). Add an encoder to "
            "core/conditioning.py for bases with non-standard prompt handling."
        ) from None


def encode_conditioning(model, captions: list[str], device,
                        *, slice_size: int = None, **kwargs) -> ConditioningBatch:
    """Encode ``captions`` with the encoder selected by
    ``model.spec.conditioning_kind``.

    Autograd mode is left to the caller (train_diffusers.py wraps this in
    ``torch.no_grad()`` with an opt-in ``enable_grad`` escape hatch for
    text-encoder-training plugins — mirrors train_sana.py's nibble_loss_fn).
    """
    encoder = _conditioning_encoder_for(model)
    return encoder(model, list(captions), device, slice_size=slice_size, **kwargs)


def encode_null_conditioning(model, device, **kwargs) -> ConditioningBatch:
    """Null (empty-caption) conditioning for classifier-free guidance and
    cond-dropout, always under ``torch.no_grad()`` — mirrors
    ``encode_null_prompt``."""
    encoder = _conditioning_encoder_for(model)
    with torch.no_grad():
        return encoder(model, [""], device, **kwargs)


# ---------------------------------------------------------------------------
# SANA reference-parity cond dropout: the learned y_embedding buffer
# ---------------------------------------------------------------------------
#
# Upstream Sana does cond dropout INSIDE the transformer
# (diffusion/model/nets/sana_blocks.py::CaptionEmbedder.token_drop): dropped
# rows are replaced with the ``y_embedder.y_embedding`` nn.Parameter — a
# buffer initialised from the full-width Gemma encoding of "" and then TRAINED
# for the rest of pretraining — and the attention mask is left untouched.
# ED's default path instead swaps in a per-step re-encoded "" and zeroes the
# mask (see debug/sana_ref/README.md row D6). ``--sana_cond_dropout y_buffer``
# selects the reference mechanism. diffusers' SanaTransformer2DModel dropped
# CaptionEmbedder entirely, so the diffusers port of the buffer is this module:
# a ``sana_y_embedding`` (T, C) nn.Parameter registered on the backbone, seeded
# at load time and saved/restored through checkpoints.

#: Parameter name on the backbone, and the state-dict spellings accepted when
#: reading an older ED checkpoint or an official-format export.
Y_EMBEDDING_PARAM = "sana_y_embedding"
Y_EMBEDDING_STATE_KEYS = (Y_EMBEDDING_PARAM, "y_embedder.y_embedding")
#: Sidecar file carrying the buffer through LoRA-only saves.
Y_EMBEDDING_SIDECAR = "sana_y_embedding.safetensors"


def uses_y_buffer_cond_dropout(model, args) -> bool:
    """True when this run should do reference-style y-buffer cond dropout.

    Raises for ``y_buffer`` on a non-SANA base — the mechanism is tied to the
    gemma_chi conditioning contract (upstream null-embed precompute) and there
    is no buffer concept elsewhere.
    """
    mode = getattr(args, "sana_cond_dropout", "reencode")
    is_sana = getattr(getattr(model, "spec", None), "conditioning_kind", None) == "gemma_chi"
    if mode == "y_buffer" and not is_sana:
        raise ValueError(
            f"--sana_cond_dropout y_buffer is SANA-only: base "
            f"{getattr(getattr(model, 'spec', None), 'id', None)!r} does not use "
            "the gemma_chi conditioning it mirrors."
        )
    return is_sana and mode == "y_buffer"


def seed_sana_y_buffer(model, pretrained: Optional[torch.Tensor] = None) -> torch.nn.Parameter:
    """Attach (or refresh) the trainable null-conditioning buffer on the backbone.

    Called from ``load_diffusers_model`` BEFORE the optimizer is built, so the
    parameter is collected by both ``_apply_unet_freeze`` (full FT) and
    ``setup_lora_training`` (LoRA — peft froze the base, this parameter is
    added after that freeze, so it stays trainable like the reference's).

    Args:
        model: DiffusersTrainingModel container (spec conditioning_kind
            'gemma_chi'; needs .backbone/.text_encoder/.tokenizer/.dtype).
        pretrained: buffer value from a resumed checkpoint/sidecar. Without
            one, the buffer is seeded exactly like upstream precompute: the
            Gemma encoding of "" padded to full max_length width (pad-token
            rows included, NOT select_index-cropped, no CHI) — upstream
            diffusion/model/nets/sana.py lines 396-410.
    """
    backbone = model.backbone
    existing = getattr(backbone, Y_EMBEDDING_PARAM, None)
    if isinstance(existing, torch.nn.Parameter):
        if pretrained is not None:
            with torch.no_grad():
                existing.data = pretrained.to(existing.device, existing.dtype)
        return existing

    if pretrained is None:
        from model.sana_text_encoder import encode_prompts
        device = model.device
        model.load_textenc_to_device(device)
        with torch.no_grad():
            embeds, _ = encode_prompts(
                model.tokenizer,
                model.text_encoder,
                [""],
                device,
                max_sequence_length=model.max_sequence_length,
                # upstream null embed encodes bare "", CHI is not prepended
                complex_human_instruction=None,
                dtype=model.dtype,
                pad_to_max_length=True,
            )
        value = embeds[0]
    else:
        value = pretrained

    param = torch.nn.Parameter(value.to(model.device).contiguous())
    # Exempt from --unet_freeze_regex: the reference trains the buffer as part
    # of the always-updated model, so parity means it survives freeze configs
    # (e.g. train_sana_video.json's "freeze .*; unfreeze attn...").
    param._ed_force_trainable = True
    backbone.register_parameter(Y_EMBEDDING_PARAM, param)
    source = "resumed checkpoint" if pretrained is not None else "encoded '' seed"
    logging.info(
        f" * SANA y_buffer cond dropout: attached {Y_EMBEDDING_PARAM} "
        f"{tuple(param.shape)} ({source}), requires_grad=True"
    )
    return param


def apply_y_buffer_cond_dropout(model, cond: ConditioningBatch,
                                cd_mask: torch.Tensor) -> ConditioningBatch:
    """Reference-parity drop: replace flagged rows' embeds with the buffer,
    leave the attention mask untouched (upstream token_drop replaces only the
    caption tensor; ``token_num`` rows beyond the batch's N are sliced off,
    an N wider than the buffer — possible with CHI budgets — zero-pads).

    Uses ``torch.where`` rather than an in-place row write so gradients reach
    the trainable buffer (embeds arrive from a ``no_grad`` text encode)."""
    param = getattr(model.backbone, Y_EMBEDDING_PARAM, None)
    if not isinstance(param, torch.nn.Parameter):
        raise RuntimeError(
            "--sana_cond_dropout y_buffer is active but the backbone carries no "
            f"{Y_EMBEDDING_PARAM!r} parameter — load_diffusers_model did not seed it "
            "(was the model built through model/diffusers_training_model.py?)."
        )
    n = cond.embeds.shape[1]
    rows = param
    if rows.shape[0] < n:
        rows = F.pad(rows, (0, 0, 0, n - rows.shape[0]))
    elif rows.shape[0] > n:
        rows = rows[:n]
    rows = rows.unsqueeze(0).expand(cond.embeds.shape[0], -1, -1)
    embeds = torch.where(cd_mask.to(cond.embeds.device)[:, None, None],
                         rows.to(cond.embeds.dtype), cond.embeds)
    return ConditioningBatch(
        embeds=embeds,
        mask=cond.mask,                    # reference parity: mask untouched
        pooled_embeds=cond.pooled_embeds,
        extras=dict(cond.extras),
    )
