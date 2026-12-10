"""torch-dtype resolution for ``TrainBaseSpec.dtype_policy``.

Lives OUTSIDE model/bases.py so the registry stays pure-Python at import
(COMMON_BASE_NOTES.md §2 design note). Ported from
``diffusers-ui/backend/model_registry/loader.py::_resolve_dtype``: spec dtype
policies are plain strings — a scalar ("bfloat16") or a per-module dict with a
"default" key ({"default": "bfloat16", "vae": "float32"}) — mapped to torch
dtypes here at load time. diffusers ``from_pretrained`` accepts the resolved
dict as-is for mixed-dtype pipelines; no component casts happen anywhere.
"""

from __future__ import annotations

import torch

_DTYPE_BY_NAME: dict[str, torch.dtype] = {
    "bfloat16": torch.bfloat16,
    "float16": torch.float16,
    "float32": torch.float32,
}


def resolve_dtype(dtype_spec: str | dict) -> torch.dtype | dict:
    """Map a spec dtype policy to torch dtype(s), recursively for dicts.

    Raises ``ValueError`` on an unknown dtype name (loud, never a silent
    fallback to a "safe" default)."""
    if isinstance(dtype_spec, dict):
        return {module: resolve_dtype(name) for module, name in dtype_spec.items()}
    try:
        return _DTYPE_BY_NAME[dtype_spec]
    except KeyError:
        raise ValueError(
            f"TrainBaseSpec declares unknown dtype {dtype_spec!r} "
            f"(known: {', '.join(sorted(_DTYPE_BY_NAME))})"
        ) from None
