#!/usr/bin/env python3
"""Extract tensorboard scalar traces from an ED run directory into CSVs
(bd g12.1 failure-signature capture).

Point it at a run dir (the one containing events.out.tfevents.*) — or at a
logdir root, in which case the newest run subdir is used. Writes:

    <out>/<tag-slug>.csv   columns: step,value          (one file per scalar tag)
    <out>/summary.csv      per-tag: n, first, last, min, max, mean, tail_slope
    <out>/grad_norms.csv   from grad_norms.pt if present (param name -> values)

tail_slope is the least-squares slope of the tag over its FINAL 25% of
points, normalized by the mean |value| — the shape of "loss creep" /
"grad-norm rise" per bead g12.1's fault classes (positive tail_slope of
loss = monotonic creep).

Usage:
    python3 scripts/tb_traces_to_csv.py RUN_DIR [--out OUT_DIR]
"""
import argparse
import os
import re
import sys
from pathlib import Path

from tensorboard.backend.event_processing import event_accumulator


def find_run_dir(path: Path) -> Path:
    if list(path.glob("events.out.tfevents.*")):
        return path
    cands = sorted(
        (d for d in path.iterdir() if d.is_dir() and list(d.glob("events.out.tfevents.*"))),
        key=lambda d: d.stat().st_mtime,
    )
    if not cands:
        sys.exit(f"No events.out.tfevents.* found under {path}")
    return cands[-1]


def tag_slug(tag: str) -> str:
    return re.sub(r"[^A-Za-z0-9]+", "_", tag).strip("_").lower()


def tail_slope(steps, values):
    n = len(values)
    if n < 8:
        return 0.0
    k = max(4, n // 4)
    xs, ys = steps[-k:], values[-k:]
    mx, my = sum(xs) / k, sum(ys) / k
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    den = sum((x - mx) ** 2 for x in xs) or 1.0
    scale = my / (abs(my) + 1e-12)  # sign-normalized magnitude guard
    return num / den / max(abs(my), 1e-12)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("run_dir", type=Path, help="run dir or logdir root")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    run_dir = find_run_dir(args.run_dir)
    out = args.out or (run_dir / "traces_csv")
    out.mkdir(parents=True, exist_ok=True)

    ea = event_accumulator.EventAccumulator(str(run_dir), size_guidance={"scalars": 0})
    ea.Reload()
    tags = ea.Tags().get("scalars", [])
    if not tags:
        sys.exit(f"No scalar tags in {run_dir}")

    print(f"run: {run_dir}  tags: {len(tags)}  -> {out}")
    summary_rows = []
    for tag in tags:
        events = ea.Scalars(tag)
        steps = [e.step for e in events]
        values = [e.value for e in events]
        csv_path = out / f"{tag_slug(tag)}.csv"
        with open(csv_path, "w", encoding="utf-8") as f:
            f.write("step,value\n")
            for s, v in zip(steps, values):
                f.write(f"{s},{v:.8g}\n")
        vmin, vmax = min(values), max(values)
        mean = sum(values) / len(values)
        summary_rows.append((tag, len(values), values[0], values[-1], vmin, vmax,
                             mean, tail_slope(steps, values)))

    with open(out / "summary.csv", "w", encoding="utf-8") as f:
        f.write("tag,n,first,last,min,max,mean,tail_slope\n")
        for r in summary_rows:
            f.write(",".join(f"{x:.8g}" if isinstance(x, float) else str(x) for x in r) + "\n")

    gnp = run_dir / "grad_norms.pt"
    if gnp.is_file():
        import torch
        data = torch.load(gnp, map_location="cpu", weights_only=False)
        with open(out / "grad_norms.csv", "w", encoding="utf-8") as f:
            f.write("param,idx,norm\n")
            for name, vals in data.items():
                for i, v in enumerate(list(vals)):
                    try:
                        f.write(f"{name},{i},{float(v):.8g}\n")
                    except (TypeError, ValueError):
                        pass
        print(f"grad_norms.csv: {len(data)} params")

    print("summary head:")
    with open(out / "summary.csv", encoding="utf-8") as f:
        for line in f.readlines()[:15]:
            print("  " + line.rstrip())


if __name__ == "__main__":
    main()
