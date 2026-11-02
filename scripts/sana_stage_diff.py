#!/usr/bin/env python3
"""Compare two per-stage tensor dump directories from the SANA video 1:1
comparison harness (bead 2up.3).

Stages are paired by (stage name, sub, counter) — the string stage ids from
utils/stage_dump.Stage — and reported in pipeline order
(utils/stage_dump.STAGE_ORDER). For every pair this prints shape/dtype for
both sides, the max and mean absolute elementwise difference, and a
pass/fail against a tolerance. Tolerance policy (bead 2up.3 item 5):

  * same dtype: fp32/fp64 -> 1e-5, bf16 -> 1e-2, integer/bool -> exact.
  * different dtypes (e.g. official fp32 vs our bf16): the DTYPE GAP IS
    ITSELF A FINDING — the row is reported as DTYPE-DIVERGENT and also
    carries the numeric diff, evaluated against the looser side's tolerance
    so the magnitude stays legible.
  * --atol overrides the numeric tolerance for every row (dtype gaps are
    still reported when shapes match but dtypes differ).

Exit 0 iff every stage key matches, else 1 (2 = no dumps found). Diffing a
directory against itself is the harness self-test: every stage must report
matching.

After the table, the FIRST divergent stage is named together with candidate
explanations drawn from doc/SANA_VIDEO_DEBUG.md §6 / debug/sana_ref/README.md
(D-rows).

Usage:
    python3 scripts/sana_stage_diff.py DIR_A DIR_B [--atol 0.0] [--allow-missing]
"""
import argparse
import json
import sys
from pathlib import Path

import torch

# make repo importable when run as a script
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from utils.stage_dump import STAGE_ORDER, Stage  # noqa: E402

# Candidate explanations per stage id — mirrors debug/sana_ref/README.md's
# disagreement table (D1–D11) and doc/SANA_VIDEO_DEBUG.md §6. Keep in sync.
CANDIDATES = {
    "frames_pyav": [
        "D11: official takes the FIRST N consecutive pyav frames; ED starts ~1 s in, "
        "linspace-resamples and jitters interior indices ±20%. Harness nulls this via "
        "--sana_harness_video_frames official."
    ],
    "frames_normalized": [
        "D11: ED stretches (after triangular random aspect trim) with cv2.INTER_LINEAR "
        "on UINT8; official resize_crop_to_fill is float bilinear + edge crop. "
        "Null in official frames-parity mode; otherwise a real data-pipeline divergence.",
    ],
    "vae_encode_raw": [
        "D1: ED posterior .sample() (stochastic) vs official mode — align with "
        "--sana_latent_sample mode.",
        "D4/D4b: VAE must run fp32 — and fp32 must be LOADED not upcast "
        "(bd 2up.3: bf16 pipeline load rounds F32 port weights; the flag now "
        "re-loads AutoencoderKLWan fp32).",
        "If inputs (stage 2) and fp32 weights are bit-equal but mu still "
        "differs ~1e-3: cuDNN TF32/algo variance between processes — isolate "
        "with --sana_harness_no_tf32 + runner --no-tf32.",
    ],
    "latents_scaled": [
        "D1: missing per-channel (z-mean)/std — align with --sana_video_latent_norm wan.",
        "D3: ED casts latents to model dtype (bf16) before noising; official stays fp32.",
    ],
    "noise": [
        "D3: randn_like over bf16 latents → bf16 noise vs official fp32 noise.",
        "RNG order: harness seed parity needs --sana_harness_noise_seed + the runner's "
        "--noise-seed equal.",
    ],
    "timesteps_sigma": [
        "D2: shipped training shift is 1.0 (flow_shift dropped by FlowMatchEuler); "
        "official training grid is 3.0 — align with --sana_flow_shift 3.0.",
        "D7: ED stratified α=1.2 draws per nibble vs official per-batch logit-normal "
        "N(0,1.0) — align with --sana_fixed_timesteps (ours index i == official i+1).",
        "t dtype: official model timestep is .long()-truncated σ'·1000; ED feeds the "
        "unrounded float. sigma sub should match when shift+index parity are pinned.",
    ],
    "noisy_latents": [
        "Inherits any stage 4/5/6 divergence; D3: ED interpolates with bf16 σ cast "
        "(scale_noise), official q_sample is fp32 (fp64 grid cast .float() per "
        "_extract_into_tensor).",
    ],
    "prompt_embeds": [
        "D5: ED pads to longest, lowercases, no select_index, Gemma may be int4 "
        "(--te_quantization none to match official bf16); official pads chi+300 "
        "max_length with select_index [0]+tail-299 — expect SHAPE differences.",
        "D6: null/uncond mechanism differs (learned in-model y_embedding vs ED's "
        "re-encoded ''); irrelevant when cond_dropout=0.",
    ],
    "model_pred": [
        "D3: ED transformer bf16 weights; official fp32 master + bf16 autocast. "
        "Stage-9 diff is conditional on stages 7/8 inputs; compare only when they match.",
    ],
    "loss_target": [
        "D10: sign convention agrees (ε−z₀).",
        "D3: ED target computed in bf16; official fp32.",
    ],
}

_CHUNK = 1 << 22  # elements per chunk; keeps peak RAM ~128 MB on frame dumps


def _auto_tol(dtype_a: str, dtype_b: str):
    """Per-dtype numeric tolerance (bead item 5). None = integer/bool exact."""
    def _is_bf16(d):
        return "bfloat16" in d or d.endswith("bf16")
    if dtype_a != dtype_b:
        # Cross-dtype: judge magnitude against the looser side.
        return 1e-2 if (_is_bf16(dtype_a) or _is_bf16(dtype_b)) else 1e-5
    if _is_bf16(dtype_a):
        return 1e-2
    if "float" in dtype_a or "float" in dtype_b:
        return 1e-5
    return 0.0  # integer/bool: exact


def _chunked_diff_stats(pa, pb):
    """(max_abs, mean_abs) over two tensors, chunked to bound memory."""
    ta = torch.load(pa, map_location="cpu")
    tb = torch.load(pb, map_location="cpu")
    if ta.shape != tb.shape:
        return None
    a, b = ta.reshape(-1), tb.reshape(-1)
    mx, total, n = 0.0, 0.0, a.numel()
    if n == 0:
        return 0.0, 0.0
    for start in range(0, n, _CHUNK):
        d = (a[start:start + _CHUNK].double() - b[start:start + _CHUNK].double()).abs()
        mx = max(mx, float(d.max()))
        total += float(d.sum())
    return mx, total / n


def load_stages(dump_dir: Path) -> dict:
    """{(stage_name, sub): [(counter, tensor_path, meta)]} with entries sorted by counter."""
    stages = {}
    for sidecar in sorted(dump_dir.glob("*.json")):
        meta = json.loads(sidecar.read_text(encoding="utf-8"))
        if not isinstance(meta, dict) or "stage" not in meta:
            continue  # not a stage sidecar (e.g. runner_summary.json)
        key = (meta["stage"], meta.get("sub") or "")
        stages.setdefault(key, []).append((meta["counter"], sidecar.with_suffix(".pt"), meta))
    for entries in stages.values():
        entries.sort()
    return stages


def stage_sort_key(key):
    name, sub = key
    try:
        order = STAGE_ORDER.index(Stage(name))
    except ValueError:  # schema drift: unknown stage sorts after known ones
        order = len(STAGE_ORDER)
    return (order, sub)


def compare_pair(entry_a, entry_b, atol):
    """Return (ok, detail, worst_max, worst_mean) for one paired dump."""
    (_, pa, ma), (_, pb, mb) = entry_a, entry_b
    for path in (pa, pb):
        if not path.is_file():
            return False, f"tensor file missing: {path.name}", None, None
    if ma["shape"] != mb["shape"]:
        return False, f"shape mismatch {ma['shape']} vs {mb['shape']}", None, None
    stats = _chunked_diff_stats(pa, pb)
    if stats is None:
        return False, "shape mismatch (tensor files)", None, None
    mx, mean = stats
    tol = atol if atol is not None else _auto_tol(ma["dtype"], mb["dtype"])
    numeric = f"maxdiff {mx:.3g} meandiff {mean:.3g} (tol {tol:g})"
    if ma["dtype"] != mb["dtype"]:
        # The dtype gap is itself a finding (bead 2up.3 item 5) — divergent
        # regardless of the numeric magnitude, which is still reported.
        verdict = "within" if mx <= tol else "exceeds"
        return False, (f"CROSS-DTYPE ({ma['dtype']} vs {mb['dtype']}); "
                       f"{numeric}; numeric {verdict} looser-side tol"), mx, mean
    return mx <= tol, numeric + (" PASS" if mx <= tol else " FAIL"), mx, mean


def compare(a_dir: Path, b_dir: Path, atol, allow_missing: bool) -> int:
    a, b = load_stages(a_dir), load_stages(b_dir)
    all_keys = sorted(set(a) | set(b), key=stage_sort_key)
    if not all_keys:
        print("RESULT: no stage dumps found in either directory", file=sys.stderr)
        return 2

    first_divergent = None
    rows = []
    for key in all_keys:
        name, sub = key
        label = f"{name}{f' [{sub}]' if sub else ''}"
        ea, eb = a.get(key, []), b.get(key, [])
        shape = ea[0][2]["shape"] if ea else eb[0][2]["shape"]
        dt_a = ea[0][2]["dtype"] if ea else "-"
        dt_b = eb[0][2]["dtype"] if eb else "-"

        if not ea or not eb:
            status = "MISSING_ON_B" if not eb else "MISSING_ON_A"
            bad = None if allow_missing else status
        elif len(ea) != len(eb):
            status = bad = f"count mismatch: {len(ea)} vs {len(eb)}"
        else:
            bad = None
            for pair in zip(ea, eb):
                ok, detail, _, _ = compare_pair(pair[0], pair[1], atol)
                if not ok:
                    bad = status = detail
                    break
            else:
                status = "match"
        if bad and first_divergent is None:
            first_divergent = (label, name)

        dtxt = f"{shape} {dt_a} / {dt_b}"
        rows.append((label, len(ea), len(eb), dtxt, status))

    w = max(len(r[0]) for r in rows)
    print(f"{'stage':{w}}  nA  nB  shape / dtypes (A / B)          status")
    for label, na, nb, dtxt, status in rows:
        print(f"{label:{w}}  {na:>2}  {nb:>2}  {dtxt:<28}  {status}")

    if first_divergent is None:
        print("\nRESULT: all stages match — first divergent stage: NONE")
        return 0
    label, name = first_divergent
    print(f"\nRESULT: first divergent stage: {label}")
    for cand in CANDIDATES.get(name, ["(no vendored explanation for this stage)"]):
        print(f"  candidate: {cand}")
    return 1


def main() -> None:
    ap = argparse.ArgumentParser(description="Diff two harness stage-dump directories")
    ap.add_argument("dir_a", type=Path)
    ap.add_argument("dir_b", type=Path)
    ap.add_argument("--atol", type=float, default=None,
                    help="override the per-dtype numeric tolerance (default: auto — "
                         "1e-5 float32, 1e-2 bfloat16, exact for int/bool)")
    ap.add_argument("--allow-missing", action="store_true",
                    help="a stage present on one side only is informational, not divergence")
    args = ap.parse_args()
    for d in (args.dir_a, args.dir_b):
        if not d.is_dir():
            sys.exit(f"Not a directory: {d}")
    sys.exit(compare(args.dir_a, args.dir_b, args.atol, args.allow_missing))


if __name__ == "__main__":
    main()
