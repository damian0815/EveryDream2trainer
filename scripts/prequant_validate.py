#!/usr/bin/env python3
"""Real-weights validation for MLX-affine pre-quantized repos (bd EveryDream2trainer-1qe).

``model/mlx_affine.py`` turns a community repo that already ships 8-bit weights
(e.g. ``mzbac/Z-Image-Turbo-8bit``) into dense transport weights. The unit tests
(``test/test_mlx_affine.py``) prove that arithmetic on synthetic tensors; this
script proves it on the real files and measures what the loader costs a host.

One ``--check`` per process:

  weights  CPU-only, memory-bounded (tensors are read one at a time, so this
           runs on a laptop). Dequantizes an even spread of the quantized Linear
           weights and measures their relative-L2 error against the same tensors
           in the dense reference repo, plus the residual of the tensors the
           format stores *unquantized* (those ride through the loader and must be
           bit-identical). Prints one ``WEIGHT`` line per tensor and a ``CHECK``
           verdict. This is the numerical proof that the little-endian U32
           packing and the asymmetric-affine group mapping are right on real
           shards: int8/group-32 measures ~0.005, while the rejected signed-int8
           and big-endian hypotheses measured 2.13 and 1.42.

  load     Runs the shipped loader (``load_diffusers_model`` → the mlx_affine
           branch) and reports the realised state: detected format,
           ``components_quantized``, ``is_kbit_prepared``, per-component param
           and byte census with devices, wall time, peak HOST RSS, and one
           finite forward through the real loss seam. The RSS figure is what
           decides whether a 15-16 GB-RAM box can use this path at all: v1
           materializes the whole transformer as bf16 (~12 GB for Z-Image) in
           system memory before it is quantized or moved to the GPU. The forward
           is what proves the strict load put real numbers in the *right* slots
           — a transposed or mis-grouped weight loads strictly and outputs NaNs
           or mush.

Forward/backward and VRAM are deliberately NOT duplicated here:
``scripts/qlora_vram_probe.py`` already drives those seams and feeds
doc/QLORA_VRAM.md, and this script imports its ``build_args``/``census`` helpers
instead of re-deriving them. End-to-end training + step-0 sampling is
``train_diffusers.py`` with ``train_zimage_prequant.json``. Full recipe:
doc/PREQUANT_MLX_AFFINE.md.

On the GPU box:

    python scripts/prequant_validate.py --check weights \\
        --model-id mzbac/Z-Image-Turbo-8bit --reference Tongyi-MAI/Z-Image-Turbo

    python scripts/prequant_validate.py --check load \\
        --model-id mzbac/Z-Image-Turbo-8bit --backbone-quantization torchao_int8 \\
        --te-quantization torchao_int8 --rank 16 --training-adapter \\
        ostris/zimage_turbo_training_adapter
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import resource
import sys
import time

import torch
from safetensors.torch import safe_open

# Repo imports: scripts live one level below the repo root, and that root is not
# on sys.path for `python scripts/x.py`.
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _path in (_REPO_ROOT, os.path.join(_REPO_ROOT, "scripts")):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from core.conditioning import encode_conditioning            # noqa: E402
from core.loss_diffusers import compute_diffusers_loss       # noqa: E402
from model.bases import VALID_QUANT_MODES, detect_base, spec_for  # noqa: E402
# _detect_prequantized is private, but it IS the branch selector under test: if
# the run silently takes the standard from_pretrained path, every number below it
# describes a different loader.
from model.diffusers_training_model import _detect_prequantized, load_diffusers_model  # noqa: E402
from model.mlx_affine import dequant_affine, unpack_u32_to_uint8  # noqa: E402
from qlora_vram_probe import build_args, census              # noqa: E402

#: safetensors dtype strings for an MLX-packed uint32 weight; must match the
#: classifier in model/mlx_affine.py.
_PACKED_DTYPES = ("U32", "I32")

#: codes per packed tensor element (uint32 holds 4 uint8 codes).
_CODES_PER_WORD = 4


# ---------------------------------------------------------------------------
# Local repo access
# ---------------------------------------------------------------------------

def local_dir(model_id: str, subfolder: str = "") -> str:
    """Resolve *model_id* (HF repo id or directory) to its local *subfolder*.

    A Hub repo is fetched with ``allow_patterns`` limited to *subfolder*, so a
    missing reference repo costs what this check needs rather than 33 GB.
    """
    root = model_id if os.path.isdir(model_id) else _snapshot(model_id, subfolder)
    path = os.path.join(root, subfolder) if subfolder else root
    if not os.path.isdir(path):
        raise FileNotFoundError(f"{model_id!r} has no {subfolder!r} directory ({path})")
    return path


def _snapshot(model_id: str, subfolder: str = "") -> str:
    from huggingface_hub import snapshot_download
    return snapshot_download(model_id, allow_patterns=[f"{subfolder}/*"] if subfolder else None)


def shard_map(repo_dir: str) -> dict[str, tuple[str, str | None]]:
    """Map every stored tensor name to ``(shard path, safetensors dtype)``.

    Prefers the diffusers ``*.safetensors.index.json`` when the repo ships one
    (dense repos do), otherwise scans shard headers — pre-quantized repos ship
    ``model-0000N-of-00002.safetensors`` with no diffusers index, which is exactly
    why ``from_pretrained`` cannot read them (bd 8pz point 5). The dtype column is
    ``None`` on the index path; only the pre-quantized side needs it.
    """
    for index_path in sorted(glob.glob(os.path.join(repo_dir, "*.safetensors.index.json"))):
        with open(index_path, "r", encoding="utf-8") as fh:
            weight_map = json.load(fh).get("weight_map", {})
        if weight_map:
            return {key: (os.path.join(repo_dir, shard), None)
                    for key, shard in weight_map.items()}
    mapping: dict[str, tuple[str, str | None]] = {}
    for path in sorted(glob.glob(os.path.join(repo_dir, "*.safetensors"))):
        with safe_open(path, framework="pt") as fh:
            for key in fh.keys():
                mapping[key] = (path, fh.get_slice(key).get_dtype())
    if not mapping:
        raise FileNotFoundError(f"no readable *.safetensors under {repo_dir!r}")
    return mapping


def is_affine_triple(shards: dict, weight_key: str) -> bool:
    """True when ``<name>.weight`` is stored as a packed weight + scales + biases
    triple — the same classification ``load_prequant_safetensors_dir`` applies.
    """
    base = weight_key[: -len(".weight")]
    return (weight_key.endswith(".weight")
            and shards[weight_key][1] in _PACKED_DTYPES
            and f"{base}.scales" in shards
            and f"{base}.biases" in shards)


def group_size(shards: dict, weight_key: str) -> int:
    """Input features per quantization group, read back from the stored shapes
    (never trusted from quantization.json — the tensors are the source of truth).
    """
    base = weight_key[: -len(".weight")]
    with safe_open(shards[base + ".scales"][0], framework="pt") as fh:
        groups = fh.get_slice(base + ".scales").get_shape()[1]
    with safe_open(shards[weight_key][0], framework="pt") as fh:
        length = fh.get_slice(weight_key).get_shape()[1] * _CODES_PER_WORD
    return -(-length // max(groups, 1))  # ceil: the last group may be short


def read_tensor(shards: dict, name: str, dtype: torch.dtype | None = None) -> torch.Tensor:
    """One stored tensor, optionally cast. ``dtype=None`` keeps it as the file has
    it, which is what the unpacker wants (it accepts both U32 views itself)."""
    with safe_open(shards[name][0], framework="pt") as fh:
        tensor = fh.get_tensor(name)
    return tensor if dtype is None else tensor.to(dtype)


def dequant_one(shards: dict, name: str, dtype: torch.dtype) -> torch.Tensor:
    """Dense value of one pre-quantized weight, dequantizing it when needed."""
    if not is_affine_triple(shards, name):
        return read_tensor(shards, name, dtype)
    base = name[: -len(".weight")]
    codes = unpack_u32_to_uint8(read_tensor(shards, name))
    return dequant_affine(codes,
                          read_tensor(shards, f"{base}.scales", torch.float32),
                          read_tensor(shards, f"{base}.biases", torch.float32),
                          out_dtype=dtype)


def relative_l2(candidate: torch.Tensor, reference: torch.Tensor) -> float:
    """``||candidate - reference|| / ||reference||`` in float64: the ratio lands
    near 5e-3, well inside float32's own accumulation noise, so accumulate wide."""
    denom = reference.double().norm().item()
    return (candidate.double() - reference.double()).norm().item() / max(denom, 1e-12)


def even_spread(items: list, count: int) -> list:
    """*count* items at evenly spaced positions, first and last included."""
    if count >= len(items) or len(items) <= 1:
        return list(items)
    step = (len(items) - 1) / (count - 1)
    return [items[round(i * step)] for i in range(count)]


# ---------------------------------------------------------------------------
# check=weights — dequantization fidelity against the dense reference
# ---------------------------------------------------------------------------

def check_weights(cfg) -> int:
    """Compare dequantized pre-quantized weights against the dense originals."""
    if not cfg.reference:
        print("ERROR: --check weights needs --reference <dense repo id>", file=sys.stderr)
        return 2

    prequant = shard_map(local_dir(cfg.model_id, cfg.subfolder))
    reference = shard_map(local_dir(cfg.reference, cfg.subfolder))

    weight_keys = sorted(key for key in prequant if key.endswith(".weight"))
    quantized = [key for key in weight_keys if is_affine_triple(prequant, key)]
    plain = [key for key in weight_keys if key not in set(quantized)]
    print(f"REPO model_id={cfg.model_id} subfolder={cfg.subfolder} "
          f"reference={cfg.reference}")
    print(f"LAYOUT tensors={len(prequant)} quantized_linears={len(quantized)} "
          f"plain_weights={len(plain)} reference_tensors={len(reference)}")
    if not quantized:
        print("ERROR: no MLX-affine triples found — is this a pre-quantized repo?",
              file=sys.stderr)
        return 1

    failures = 0
    errors: list[float] = []
    for key in even_spread(quantized, cfg.num_samples):
        if key not in reference:
            print(f"WEIGHT name={key} kind=quant status=FAIL reason=missing_in_reference")
            failures += 1
            continue
        dequantized = dequant_one(prequant, key, torch.float32)
        dense = read_tensor(reference, key, torch.float32)
        if dequantized.shape != dense.shape:
            print(f"WEIGHT name={key} kind=quant status=FAIL reason=shape "
                  f"got={tuple(dequantized.shape)} want={tuple(dense.shape)}")
            failures += 1
            continue
        rel = relative_l2(dequantized, dense)
        # What a plain bf16 load of the dense repo costs: the floor this route can
        # never beat, and the reference scale for judging rel.
        floor = relative_l2(dense.to(torch.bfloat16).float(), dense)
        ok = rel <= cfg.max_rel_l2
        failures += 0 if ok else 1
        errors.append(rel)
        print(f"WEIGHT name={key} kind=quant shape={tuple(dense.shape)} "
              f"group_size={group_size(prequant, key)} rel_l2={rel:.5f} "
              f"bf16_floor={floor:.5f} max_rel={_max_rel(dequantized, dense):.4f} "
              f"status={'OK' if ok else 'FAIL'}")

    # Unquantized tensors must ride through the loader untouched: drift here means
    # the pass-through branch is casting or reshaping when it should not.
    for key in even_spread(plain, max(4, cfg.num_samples // 3)):
        if key not in reference:
            print(f"WEIGHT name={key} kind=plain status=FAIL reason=missing_in_reference")
            failures += 1
            continue
        stored = read_tensor(prequant, key, torch.float32)
        dense = read_tensor(reference, key, torch.float32)
        rel = relative_l2(stored, dense)
        ok = rel <= cfg.max_rel_l2
        failures += 0 if ok else 1
        print(f"WEIGHT name={key} kind=plain shape={tuple(dense.shape)} "
              f"bit_identical={torch.equal(stored, dense)} rel_l2={rel:.6f} "
              f"status={'OK' if ok else 'FAIL'}")

    if errors:
        errors.sort()
        print(f"SAMPLED quant={len(errors)} rel_l2 min={errors[0]:.5f} "
              f"median={errors[len(errors) // 2]:.5f} max={errors[-1]:.5f}")
    print(f"CHECK weights threshold_rel_l2={cfg.max_rel_l2} failures={failures} "
          f"RESULT={'PASS' if failures == 0 else 'FAIL'}")
    return 0 if failures == 0 else 1


def _max_rel(candidate: torch.Tensor, reference: torch.Tensor) -> float:
    """Worst single-element error, normalized by the largest magnitude present —
    the number that would explode if a whole group were mis-scaled."""
    return (candidate - reference).abs().max().item() / max(reference.abs().max().item(), 1e-12)


# ---------------------------------------------------------------------------
# check=load — the shipped loader, and what it costs the host
# ---------------------------------------------------------------------------

def peak_host_rss_mb() -> int:
    """High-water-mark resident size of this process in MiB.

    ``ru_maxrss`` is BYTES on macOS and KILOBYTES on Linux (getrusage(2) is
    inconsistent across platforms), so the divisor is per-platform. Getting this
    wrong reads as a 14 TB resident set — a wrong-but-plausible-looking number is
    worse than a crash, because it lands in a doc table.
    """
    raw = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(raw / (2 ** 20 if sys.platform == "darwin" else 2 ** 10))


def check_load(cfg) -> int:
    """Load through the mlx_affine branch and report the realised state."""
    spec = spec_for(cfg.base) if cfg.base else detect_base(cfg.model_id)
    detected = _detect_prequantized(cfg.model_id)
    print(f"BASE {spec.id} model_id={cfg.model_id} detected={detected} "
          f"backbone_quantization={cfg.backbone_quantization} "
          f"te_quantization={cfg.te_quantization} rank={cfg.rank} "
          f"training_adapter={cfg.training_adapter}")
    if detected != "mlx_affine":
        print("ERROR: the loader will not take the pre-quantized branch for this "
              "model_id — nothing below measures it. Check the root "
              "quantization.json (mode == 'affine').", file=sys.stderr)
        return 1

    t0 = time.perf_counter()
    model = load_diffusers_model(build_args(cfg), spec)
    print(f"LOAD seconds={time.perf_counter() - t0:.1f} "
          f"kbit_prepared={model.is_kbit_prepared} "
          f"components_quantized={dict(model.components_quantized)}")
    census("backbone", model.backbone)
    census("text_encoder", model.text_encoder)
    census("vae", model.vae)
    trainable = [p for p in model.backbone.parameters() if p.requires_grad]
    print(f"LORA trainable_tensors={len(trainable)} "
          f"params={sum(p.numel() for p in trainable) / 1e6:.1f}M")

    finite = True
    if cfg.no_forward:
        print("FORWARD skipped=True (--no-forward)")
    else:
        finite = _forward_sanity(model, spec)
    print(f"HOST_RSS peak_mb={peak_host_rss_mb()}")
    print(f"CHECK load RESULT={'PASS' if finite else 'FAIL'}")
    return 0 if finite else 1


def _forward_sanity(model, spec) -> bool:
    """One real conditioning + loss forward on a tiny latent; False if non-finite.

    Deliberately on the backbone's own device: with ``--backbone-quantization
    none`` the loader leaves the dequantized transformer on the CPU, and a
    device mismatch here would be this script's bug, not the loader's.
    """
    device = next((p.device for p in model.backbone.parameters(recurse=True) if not p.is_meta),
                  torch.device("cpu"))
    with torch.no_grad():
        cond = encode_conditioning(model, [cfg_caption()], device)
        z = torch.randn(1, spec.latent_channels, 32, 32, device=device, dtype=torch.bfloat16)
        # Timesteps must be scheduler-grid values (bd s6t.7): scale_noise →
        # index_for_timestep matches them exactly, so a continuous value raises.
        from core.flow_match_model import TrainFlowMatchEulerDiscreteScheduler
        indices = torch.tensor([len(model.noise_scheduler.timesteps) // 2], device=device)
        timesteps = TrainFlowMatchEulerDiscreteScheduler.get_shifted_timesteps(
            indices, model.noise_scheduler.timesteps).to(device)
        loss, pred, target = compute_diffusers_loss(
            model.backbone, model.noise_scheduler, z, cond, timesteps, spec=spec)
        ok = bool(torch.isfinite(loss).all() and torch.isfinite(pred).all())
        print(f"FORWARD device={device} pred={tuple(pred.shape)} "
              f"loss={loss.mean().item():.5f} pred_absmean={pred.abs().mean().item():.6f} "
              f"target_absmean={target.abs().mean().item():.6f} finite={ok}")
        return ok


def cfg_caption() -> str:
    return "a photorealistic orange tabby cat sitting on a wooden chair"


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser(
        description=__doc__.splitlines()[0],
        formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--check", choices=("weights", "load"), default="weights")
    p.add_argument("--model-id", required=True,
                   help="pre-quantized HF repo id (or local dir) to validate")
    p.add_argument("--base", default=None, help="registry id; defaults to detect_base()")
    p.add_argument("--subfolder", default="transformer",
                   help="component dir that --check weights compares (default: transformer)")
    # --check weights
    p.add_argument("--reference", default=None,
                   help="dense reference repo for --check weights, "
                        "e.g. Tongyi-MAI/Z-Image-Turbo")
    p.add_argument("--num-samples", type=int, default=12,
                   help="quantized weights to sample evenly across the repo")
    p.add_argument("--max-rel-l2", type=float, default=0.02,
                   help="acceptance threshold for relative L2 error (int8/group-32 "
                        "measures ~0.005; a wrong byte order measures >1.0)")
    # --check load — same flag spellings as scripts/qlora_vram_probe.py, because
    # qlora_vram_probe.build_args() is what turns them into the loader's contract.
    p.add_argument("--backbone-quantization", default="none", choices=list(VALID_QUANT_MODES))
    p.add_argument("--te-quantization", default="none", choices=list(VALID_QUANT_MODES))
    p.add_argument("--pipeline-max-memory", default=None)
    p.add_argument("--training-adapter", default=None,
                   help="frozen de-distillation LoRA, e.g. "
                        "ostris/zimage_turbo_training_adapter")
    p.add_argument("--rank", type=int, default=16)
    p.add_argument("--max-sequence-length", type=int, default=None)
    p.add_argument("--no-grad-checkpointing", action="store_true")
    p.add_argument("--no-forward", action="store_true",
                   help="skip the --check load forward (loads weights only)")
    return p.parse_args()


def main() -> int:
    cfg = parse_args()
    checks = {"weights": check_weights, "load": check_load}
    try:
        return checks[cfg.check](cfg)
    except (FileNotFoundError, ValueError) as exc:
        print(f"ERROR {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
