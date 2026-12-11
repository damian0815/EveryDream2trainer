#!/usr/bin/env python3
"""Generate tiny synthetic datasets for bd at0 GPU checks on a fresh box.

Video set (checks 2 & 4): mp4 clips + sibling .json sidecars with captions
(g12 format — start/end time optional). Sized for SANA-Video: 16 fps,
>=81 frames (max_train_frames default), 768x480 landscape.

Image set (check 3): 1024x1024 PNGs + sibling .json sidecars.

Usage (on the box, from the repo root):
    .venv/bin/python scripts/at0_synth_data.py --video-out /workspace/at0/vdata \
                                               --image-out /workspace/at0/idata
"""
import argparse
import json
import os

import numpy as np
from PIL import Image


def _frames(width: int, height: int, n: int, seed: int):
    rng = np.random.default_rng(seed)
    xs = np.linspace(0, width - 1, width, dtype=np.float32)
    ys = np.linspace(0, height - 1, height, dtype=np.float32)
    gx, gy = np.meshgrid(xs, ys)
    base = (0.5 + 0.5 * np.sin(gx / 37.0 + gy / 53.0)) * 60  # smooth backdrop
    for i in range(n):
        frame = np.stack(
            [
                base + 30,                        # R
                base + 10 + 15 * np.sin(i / 7.0), # G
                base,                             # B
            ],
            axis=-1,
        )
        # a moving square gives genuine temporal motion
        cx = int((0.1 + 0.8 * i / max(n - 1, 1)) * width)
        cy = int((0.3 + 0.4 * np.sin(i / 9.0)) * height)
        s = min(width, height) // 8
        y0, y1 = max(cy - s, 0), min(cy + s, height)
        x0, x1 = max(cx - s, 0), min(cx + s, width)
        frame[y0:y1, x0:x1] = (200, 90, 40)
        frame += rng.normal(0, 2.0, frame.shape).astype(np.float32)
        yield np.clip(frame, 0, 255).astype(np.uint8)


def write_videos(out_dir: str, count: int) -> None:
    import imageio.v2 as imageio

    os.makedirs(out_dir, exist_ok=True)
    for k in range(count):
        stem = f"at0_clip{k:02d}"
        path = os.path.join(out_dir, stem + ".mp4")
        if os.path.isfile(path):
            print(f"exists, skipping: {path}")
            continue
        writer = imageio.get_writer(path, fps=16, codec="libx264",
                                    quality=8, macro_block_size=8)
        for frame in _frames(768, 480, 128, seed=100 + k):  # 8 s @ 16 fps
            writer.append_data(frame)
        writer.close()
        with open(os.path.join(out_dir, stem + ".json"), "w") as f:
            json.dump({"caption": f"a blue and green striped field, "
                                  f"a red square slides steadily to the right, "
                                  f"static camera, take {k}"}, f)
        print("wrote", path)


def write_images(out_dir: str, count: int, size: int = 1024) -> None:
    os.makedirs(out_dir, exist_ok=True)
    rng = np.random.default_rng(7)
    palette = ["a red circle centered on a checkerboard", "vertical stripes",
               "a diagonal gradient with a square", "concentric rings",
               "a spiral pattern", "random polygons", "a noisy texture field",
               "a split-complement gradient"]
    for k in range(count):
        stem = f"at0_img{k:02d}"
        path = os.path.join(out_dir, stem + ".png")
        if os.path.isfile(path):
            print(f"exists, skipping: {path}")
            continue
        xs = np.linspace(0, 1, size, dtype=np.float32)
        gx, gy = np.meshgrid(xs, xs)
        phase = k * 0.7
        r = 128 + 127 * np.sin(12 * gx + phase)
        g = 128 + 127 * np.sin(12 * gy + phase)
        b = 255 * (gx * gy)
        img = np.stack([r, g, b], axis=-1).clip(0, 255).astype(np.uint8)
        img = img + rng.normal(0, 4, img.shape).astype(np.int16)
        Image.fromarray(np.clip(img, 0, 255).astype(np.uint8)).save(path)
        with open(os.path.join(out_dir, stem + ".json"), "w") as f:
            json.dump({"caption": palette[k % len(palette)]}, f)
        print("wrote", path)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--video-out", default="/workspace/at0/vdata")
    ap.add_argument("--image-out", default="/workspace/at0/idata")
    ap.add_argument("--videos", type=int, default=4)
    ap.add_argument("--images", type=int, default=8)
    args = ap.parse_args()
    write_videos(args.video_out, args.videos)
    write_images(args.image_out, args.images)


if __name__ == "__main__":
    main()
