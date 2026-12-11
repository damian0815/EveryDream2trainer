"""MLX-affine dequantization primitives (bd EveryDream2trainer-8pz).

Reads community repos that ship weights pre-quantized in the MLX affine
format (e.g. mzbac/Z-Image-Turbo-8bit) and dequantizes them to dense
transport weights, so training can proceed through the existing spec-driven
loader without the bf16 download + quantize-on-load round trip.

Storage format (verified against the real shards on 2026-12-11 — see
EveryDream2trainer-8pz design and doc/PREQUANT_MLX_AFFINE.md):

- A quantized ``nn.Linear`` weight ``[out, in]`` is stored as THREE tensors
  under the normal diffusers key names:
    ``<name>.weight``  U32  ``[out, in // 4]`` — each uint32 packs 4
                        consecutive 8-bit codes along the input dim,
                        little-endian (byte0 = first code).
    ``<name>.scales``  F32  ``[out, ceil(in / group_size)]``
    ``<name>.biases``  F32  ``[out, ceil(in / group_size)]`` — the per-group
                        minimum (MLX affine is asymmetric; codes are
                        UNSIGNED in [0, 2**bits) with ``bits=8``).
  Dequantization is ``weight = q.float() * scales_expanded + biases_expanded``.
  Measured vs the dense reference: 0.48 % relative L2 for
  ``layers.0.attention.to_k`` (int8/32 round-trip error). The signed-int8
  and big-endian hypotheses were tested and rejected (2.13 / 1.42).
- Everything else (norm weights, biases, embedders, patch proj) is stored
  unquantized as F32 under its usual key and passes through untouched
  (bit-identical to the dense repo, verified).

This module is deliberately pure torch + safetensors: NO diffusers, NO
torchao, NO MLX imports, so it unit-tests on CPU with zero downloads.
"""
from __future__ import annotations

import glob
import os
from typing import Any

import torch
from safetensors.torch import safe_open

#: safetensors hands back a U32 tensor in whatever 32-bit integer type the torch
#: build has: modern torch (>= 2.15, measured) has a native ``uint32`` and uses it,
#: older builds (no ``uint32`` dtype) materialize the same bytes as ``int32``. Both
#: are the MLX packing; the code order is read from the raw bytes, so the signed
#: view needs no conversion, only a reinterpretation.
_PACKED_DTYPES = (torch.int32, torch.uint32)


def unpack_u32_to_uint8(packed: torch.Tensor) -> torch.Tensor:
    """Split an MLX-packed ``[out, in // 4]`` uint32 tensor into the
    ``[out, in]`` uint8 code tensor.

    The on-file byte order is little-endian (byte0 = code 0). Reading the
    raw buffer as ``uint8`` reproduces file byte order on any platform, so
    no endianness fixup is needed here (asserted by tests).

    Args:
        packed: contiguous 2-D uint32 or int32 tensor (safetensors picks the
            signed or unsigned view of the same U32 storage depending on the
            torch build — see :data:`_PACKED_DTYPES`).

    Returns:
        uint8 tensor ``[out, packed.shape[1] * 4]``.
    """
    if packed.ndim != 2:
        raise ValueError(f"expected a 2-D packed weight, got shape {tuple(packed.shape)}")
    if packed.dtype == torch.uint32:
        # Reinterpretation, not conversion: same bytes, signed view, so the
        # uint8 path below has one implementation for both torch generations.
        packed = packed.view(torch.int32)
    elif packed.dtype != torch.int32:
        raise ValueError(
            f"expected a uint32 or int32-viewed tensor (MLX U32 packing), got {packed.dtype}")
    return packed.contiguous().view(torch.uint8).reshape(packed.shape[0], -1)


def dequant_affine(
    q: torch.Tensor,
    scales: torch.Tensor,
    biases: torch.Tensor,
    group_size: int | None = None,
    out_dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """Dequantize MLX affine uint8 codes: ``w = q.float() * scales + biases``
    with each scale/bias broadcast over its input-dim group.

    Args:
        q: uint8 codes ``[out, in]`` (e.g. from :func:`unpack_u32_to_uint8`).
        scales: F32 ``[out, groups]``.
        biases: F32 ``[out, groups]`` — the per-group minimum.
        group_size: elements per group; inferred as ``in // groups`` when
            omitted. The LAST group may be shorter when ``in`` is not
            divisible by the group size — the group count is read from
            ``scales.shape[1]``, never assumed from ``in // group_size``.
        out_dtype: dtype of the returned dense tensor.

    Returns:
        Dense tensor ``[out, in]`` in *out_dtype*.
    """
    if q.ndim != 2:
        raise ValueError(f"expected 2-D codes, got shape {tuple(q.shape)}")
    if scales.shape != biases.shape:
        raise ValueError(f"scales {tuple(scales.shape)} and biases {tuple(biases.shape)} must match")
    out, length = q.shape
    groups = scales.shape[1]
    if scales.shape[0] != out:
        raise ValueError(f"scales rows {scales.shape[0]} != out features {out}")
    if group_size is None:
        group_size = length // groups
    if group_size * groups < length:
        raise ValueError(
            f"group_size {group_size} x groups {groups} does not cover {length} input features")

    expanded_scales = scales.float().repeat_interleave(group_size, dim=1)[:, :length]
    expanded_biases = biases.float().repeat_interleave(group_size, dim=1)[:, :length]
    return (q.to(torch.float32) * expanded_scales + expanded_biases).to(out_dtype)


def load_prequant_safetensors_dir(
    repo_dir: str,
    out_dtype: torch.dtype = torch.bfloat16,
) -> dict[str, torch.Tensor]:
    """Dequantize every MLX-affine weight triple found in ``*.safetensors``
    files under *repo_dir* and return a diffusers-compatible dense state
    dict.

    Classification (per the mzbac format):
      - ``<name>.weight`` with U32/I32 dtype and ``<name>.scales`` +
        ``<name>.biases`` siblings → unpack + :func:`dequant_affine` to
        ``<name>.weight`` dense.
      - every other tensor (F32 weights/biases, norms, embedders) → passed
        through unchanged.
      - the ``.scales`` / ``.biases`` pseudo-keys are dropped.

    Group size is read from the stored tensors (``in // scales.shape[1]``),
    so no quantization.json is required here.

    Args:
        repo_dir: directory containing ``*.safetensors`` shards (searched
            non-recursively).
        out_dtype: dtype for dequantized weights.

    Returns:
        ``{param_name: dense_cpu_tensor}`` ready for
        ``module.load_state_dict``.
    """
    paths = sorted(glob.glob(os.path.join(repo_dir, "*.safetensors")))
    if not paths:
        raise FileNotFoundError(f"no *.safetensors files under {repo_dir!r}")

    # Header-only pass first: a triple's .weight/.scales/.biases may land in
    # different shards, so classification must see the union of all keys.
    index: dict[str, tuple[str, str]] = {}  # key -> (shard path, dtype str)
    for path in paths:
        with safe_open(path, framework="pt") as f:
            for key in f.keys():
                index[key] = (path, f.get_slice(key).get_dtype())

    handles: dict[str, Any] = {}

    def handle(path: str):
        if path not in handles:
            handles[path] = safe_open(path, framework="pt")
        return handles[path]

    try:
        state: dict[str, torch.Tensor] = {}
        for key, (path, dtype) in index.items():
            if key.endswith((".scales", ".biases")):
                continue  # consumed together with their .weight triple
            base = key[: -len(".weight")] if key.endswith(".weight") else None
            if (base is not None and dtype in ("U32", "I32")
                    and f"{base}.scales" in index and f"{base}.biases" in index):
                q = unpack_u32_to_uint8(handle(path).get_tensor(key))
                state[key] = dequant_affine(
                    q,
                    handle(index[f"{base}.scales"][0]).get_tensor(f"{base}.scales"),
                    handle(index[f"{base}.biases"][0]).get_tensor(f"{base}.biases"),
                    out_dtype=out_dtype)
            else:
                state[key] = handle(path).get_tensor(key)
    finally:
        for h in handles.values():
            h.__exit__(None, None, None)
    return state
