#!/usr/bin/env python3
"""Tile selected frames of sample videos into a labelled PNG grid
(bd g12.1 corruption-signature visual writeup).

    python3 scripts/video_frames_grid.py VID1.mp4 [VID2.mp4 ...] --out GRID.png

Each input video becomes one row; frames are sampled evenly across the clip
(--per-video count), downscaled to --width. Row label is the filename stem
(sg99-style prefixes survive). Depends only on cv2 + PIL (both ED deps).
"""
import argparse
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw


def grab_frames(path: Path, n: int, width: int):
    cap = cv2.VideoCapture(str(path))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
    idxs = [int(i * total / max(n - 1, 1)) for i in range(n)] if n > 1 else [total // 2]
    out = []
    for want in idxs:
        cap.set(cv2.CAP_PROP_POS_FRAMES, want)
        ok, frame = cap.read()
        if not ok:
            break
        h = int(frame.shape[0] * width / frame.shape[1])
        out.append(cv2.resize(frame, (width, h), interpolation=cv2.INTER_AREA))
    cap.release()
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("videos", type=Path, nargs="+")
    ap.add_argument("--out", type=Path, default=Path("grid.png"))
    ap.add_argument("--per-video", type=int, default=6)
    ap.add_argument("--width", type=int, default=192)
    args = ap.parse_args()

    label_w, row_h_pad = 300, 8
    tiles, labels = [], []
    for v in args.videos:
        frames = grab_frames(v, args.per_video, args.width)
        if not frames:
            print(f"no frames: {v}")
            continue
        strip = np.concatenate(frames, axis=1)[:, :, ::-1]  # BGR->RGB, horizontal
        tiles.append(strip)
        labels.append(v.stem[:70])
    if not tiles:
        raise SystemExit("no videos decoded")

    h = max(t.shape[0] for t in tiles)
    w = max(t.shape[1] for t in tiles)
    canvas = Image.new("RGB", (label_w + w, (h + row_h_pad) * len(tiles) + 4), "white")
    d = ImageDraw.Draw(canvas)
    y = 2
    for tile, lab in zip(tiles, labels):
        im = Image.fromarray(tile.astype(np.uint8))
        canvas.paste(im, (label_w, y))
        d.text((6, y + h // 2), lab, fill="black")
        y += h + row_h_pad
    canvas.save(args.out)
    print(f"wrote {args.out} ({len(tiles)} rows)")


if __name__ == "__main__":
    main()
