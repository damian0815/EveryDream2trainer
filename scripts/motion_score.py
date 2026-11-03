#!/usr/bin/env python3
"""Per-tile motion scores for a cuts_to_json dataset (bd EveryDream2trainer-1pb).

Protocol replicates the SANA-Video paper's motion measurement (section D):
sample frames every 0.5 s, resize to 320x576 (HxW as printed in the paper),
compute the mean optical-flow magnitude for each consecutive pair, average over
pairs. The official loader hard-wires fps=16 so unimatch_ratio = 16/16 = 1.0:
the measured value passes through unchanged into f" motion score: {int(score)}."
(vendored at debug/sana_ref/text_encoder_gemma.py:305-345).

Two estimators over ONE decode pass:
  farneback  cv2 classic dense flow (CPU; accurate for the small displacements
             a tableau film has, underestimates large motion)
  raft       torchvision RAFT_small on MPS (learned net; same px-displacement
             quantity class as the official UniMatch, unlike Farneback)

Stages (re-runnable independently, per the issue's "scores and captions produced
independently" requirement):
  --measure         -> motion_scores.jsonl (raw per-pair values + mean/max)
  --apply-manifest  -> copies scores into tiles.jsonl records as motion{} field
  --inject-suffix   -> appends " motion score: N." to each sidecar caption
                       (idempotent: any existing trailing suffix is replaced)

The suffix route needs no training-code change: data/every_dream.py:173 injects
--default_motion_score only when the caption lacks 'motion score:' (case-insens.),
so a suffixed sidecar carries its own per-item score.
"""
import argparse
import glob
import json
import logging
import os
import re
import sys
import tempfile
from multiprocessing import Pool

import cv2
import numpy as np

logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')

SAMPLE_INTERVAL_SEC = 0.5        # paper section D
MEASURE_H, MEASURE_W = 320, 576  # "reshape them into 320x576" (HxW as printed)
OFFICIAL_FPS = 16                # fps hard-wired in the official loader
UNIMATCH_RATIO = OFFICIAL_FPS / OFFICIAL_FPS  # = 1.0; pass-through

SUFFIX_RE = re.compile(r'\s*motion score:\s*\d+\.?\s*$', re.I)


# --- protocol -----------------------------------------------------------------
def plan_frame_offsets(window_frames, fps):
    """Source-frame offsets (within the content window) sampled every 0.5 s.
    For window=122 @24fps: [0, 12, 24, ..., 120] -> 11 frames, 10 pairs."""
    stride = max(1, round(SAMPLE_INTERVAL_SEC * fps))
    return list(range(0, window_frames + 1, stride))


# --- decoding -------------------------------------------------------------------
def decode_sampled_frames(clip_path, content_start, content_end, offsets):
    """RGB uint8 arrays at source-frame indices content_start+o for o in offsets.

    Single backward seek to content_start, stream forward; CFR-verified by
    pts (bd-0l6 makes this fast). Tolerates a missing tail frame by skipping
    that offset rather than failing the tile."""
    import av
    from fractions import Fraction
    wanted = {o: i for i, o in enumerate(offsets)}
    out = {}
    container = av.open(clip_path, options={'fflags': 'ignidx', 'err_detect': 'ignore_err'})
    try:
        stream = container.streams.video[0]
        fps = float(stream.average_rate)
        tb = Fraction(stream.time_base)
        start_sec = content_start * float(1 / fps)
        container.seek(int(Fraction(start_sec) / tb), stream=stream)
        stream.codec_context.flush_buffers()
        for packet in container.demux(stream):
            try:
                frames = packet.decode()
            except Exception:
                continue
            for frame in frames:
                if frame.pts is None:
                    continue
                idx = int(round(float(frame.pts * tb) * fps))
                off = idx - content_start
                if off < 0:
                    continue
                if off > offsets[-1]:
                    return _ordered(out, offsets)
                if off in wanted:
                    out[off] = frame.to_ndarray(format='rgb24')
    finally:
        container.close()
    return _ordered(out, offsets)


def _ordered(found, offsets):
    return [found[o] for o in offsets if o in found]


# --- estimators -----------------------------------------------------------------
def prep_gray_pair(a, b):
    ga = cv2.cvtColor(cv2.resize(a, (MEASURE_W, MEASURE_H)), cv2.COLOR_RGB2GRAY)
    gb = cv2.cvtColor(cv2.resize(b, (MEASURE_W, MEASURE_H)), cv2.COLOR_RGB2GRAY)
    return ga, gb


def farneback_magnitude(a, b):
    ga, gb = prep_gray_pair(a, b)
    flow = cv2.calcOpticalFlowFarneback(ga, gb, None, pyr_scale=0.5, levels=4,
                                        winsize=21, iterations=3, poly_n=5,
                                        poly_sigma=1.2, flags=0)
    mag, _ = cv2.cartToPolar(flow[..., 0], flow[..., 1])
    return float(mag.mean())


class RaftEstimator:
    """torchvision RAFT_small; loads lazily on first use (one per worker)."""
    _model = None
    _device = None

    def magnitude(self, a, b):
        import torch
        if RaftEstimator._model is None:
            from torchvision.models.optical_flow import raft_small, Raft_Small_Weights
            dev = 'mps' if torch.backends.mps.is_available() else 'cpu'
            RaftEstimator._device = dev
            RaftEstimator._model = raft_small(
                weights=Raft_Small_Weights.DEFAULT, progress=False).to(dev).eval()

        def to_t(img):
            t = torch.from_numpy(cv2.resize(img, (MEASURE_W, MEASURE_H)))
            return t.permute(2, 0, 1).float().div_(127.5).sub_(1.0)

        dev = RaftEstimator._device
        with torch.no_grad():
            ta = to_t(a).unsqueeze(0).to(dev)
            tb = to_t(b).unsqueeze(0).to(dev)
            flow = RaftEstimator._model(ta, tb)[-1]           # (1,2,H,W)
        fx, fy = flow[0].cpu().numpy()
        return float(np.sqrt(fx * fx + fy * fy).mean())


def measure_tile(job):
    """Worker entry: (clip, F, end, offsets, use_raft, use_fb) -> score record."""
    clip, fs, fe, offsets, use_raft, use_fb = job
    frames = decode_sampled_frames(clip, fs, fe, offsets)
    pairs = list(zip(frames, frames[1:]))
    rec = {'clip': clip, 'content_frames': [fs, fe],
           'n_frames': len(frames), 'n_pairs': len(pairs)}
    if len(pairs) < 2:
        rec['error'] = 'fewer than 2 frame pairs decoded'
        return rec
    if use_fb:
        vals = [farneback_magnitude(a, b) for a, b in pairs]
        rec['farneback_pairs'] = [round(v, 3) for v in vals]
        rec['farneback_mean'] = round(float(np.mean(vals)), 3)
        rec['farneback_max_pair'] = round(float(np.max(vals)), 3)
    if use_raft:
        est = RaftEstimator()
        vals = [est.magnitude(a, b) for a, b in pairs]
        rec['raft_pairs'] = [round(v, 3) for v in vals]
        rec['raft_mean'] = round(float(np.mean(vals)), 3)
        rec['raft_max_pair'] = round(float(np.max(vals)), 3)
    return rec


# --- scoring / injection --------------------------------------------------------
def to_score(mean_flow, mode):
    """Official uses int(score * ratio) (floor). Modes let the dataset owner choose
    floor / round / round-with-floor-1 after seeing the distribution."""
    if mode == 'floor':
        return int(mean_flow)
    if mode == 'round':
        return int(round(mean_flow))
    if mode == 'round_min1':                     # keep tokens inside the >=1 band
        return max(1, int(round(mean_flow)))
    raise ValueError(f'unknown score mode {mode}')


def inject_suffix(sidecar_path, score):
    """Replace (or add) the trailing ' motion score: N.' phrase. Idempotent."""
    with open(sidecar_path, encoding='utf-8') as f:
        data = json.load(f)
    cap = (data.get('caption') or '').rstrip()
    cap = SUFFIX_RE.sub('', cap)                 # strip existing suffix first
    data['caption'] = cap + f" motion score: {int(score)}."
    tmp_fd, tmp_path = tempfile.mkstemp(dir=os.path.dirname(sidecar_path), suffix='.tmp')
    try:
        with os.fdopen(tmp_fd, 'w', encoding='utf-8') as f:
            json.dump(data, f)
        os.replace(tmp_path, sidecar_path)
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
    return data['caption']


# --- stages ---------------------------------------------------------------------
def load_records(manifest_path, clips_dir):
    records = []
    with open(manifest_path, encoding='utf-8') as f:
        for line in f:
            if not line.strip():
                continue
            rec = json.loads(line)
            rec['clip'] = os.path.join(clips_dir, os.path.basename(rec['clip']))
            rec['sidecar'] = os.path.join(clips_dir, os.path.basename(rec['sidecar']))
            records.append(rec)
    return records


def stage_measure(args):
    records = load_records(args.manifest, args.clips_dir)
    if args.limit:
        records = records[:args.limit]
    # probe one tile for fps (they share one source file; first tile is enough)
    import av
    with av.open(records[0]['clip']) as c:
        fps = float(c.streams.video[0].average_rate)
    offsets = plan_frame_offsets(args.window_frames if args.window_frames
                                 else _infer_window(records), fps)
    logging.info(f'sampling {len(offsets)} frames ({offsets[0]}..{offsets[-1]} '
                 f'every {offsets[1]} frames) at {fps} fps')

    use_raft = args.estimator in ('raft', 'both')
    use_fb = args.estimator in ('farneback', 'both')
    jobs = [(r['clip'], r['content_frames'][0], r['content_frames'][1],
             offsets, use_raft, use_fb) for r in records]

    out = open(args.out, 'w', encoding='utf-8')
    n_err = 0
    try:
        if args.procs > 1 and not use_raft:   # MPS model must not fork per worker
            with Pool(args.procs) as pool:
                for i, rec in enumerate(pool.imap(measure_tile, jobs, chunksize=8), 1):
                    if rec.get('error'):
                        n_err += 1
                        logging.warning(f"{rec['clip']}: {rec['error']}")
                    out.write(json.dumps(rec) + '\n')
                    if i % 50 == 0:
                        logging.info(f'measured {i}/{len(jobs)}')
        else:
            for i, job in enumerate(jobs, 1):
                rec = measure_tile(job)
                if rec.get('error'):
                    n_err += 1
                    logging.warning(f"{rec['clip']}: {rec['error']}")
                out.write(json.dumps(rec) + '\n')
                if i % 50 == 0:
                    logging.info(f'measured {i}/{len(jobs)}')
    finally:
        out.close()
    logging.info(f'wrote {len(jobs)} records to {args.out} ({n_err} errors)')
    return 1 if n_err else 0


def _infer_window(records):
    return records[0]['content_frames'][1] - records[0]['content_frames'][0]


def stage_apply(args):
    scores = {}
    for line in open(args.scores, encoding='utf-8'):
        rec = json.loads(line)
        scores[os.path.basename(rec['clip'])] = rec
    manifest = args.manifest or os.path.join(args.clips_dir, 'tiles.jsonl')
    records = load_records(manifest, args.clips_dir)
    missing = 0
    with tempfile.NamedTemporaryFile('w', dir=args.clips_dir, delete=False,
                                     suffix='.jsonl.tmp', encoding='utf-8') as tmp:
        for rec in records:
            s = scores.get(os.path.basename(rec['clip']))
            if s is None or s.get('error') or f'{args.apply_estimator}_mean' not in s:
                missing += 1
            else:
                rec['motion'] = {
                    'estimator': args.apply_estimator,
                    'mean_flow': s[f'{args.apply_estimator}_mean'],
                    'max_pair': s[f'{args.apply_estimator}_max_pair'],
                    'score_mode': args.score_mode,
                    'score': to_score(s[f'{args.apply_estimator}_mean'], args.score_mode),
                }
            tmp.write(json.dumps(rec) + '\n')
        tmp_path = tmp.name
    os.replace(tmp_path, manifest)
    logging.info(f'updated manifest {manifest}: {len(records) - missing}/{len(records)} '
                 f'tiles given motion[{args.apply_estimator}] + score({args.score_mode}), '
                 f'{missing} missing scores')
    return 1 if missing else 0


def stage_inject(args):
    manifest = args.manifest or os.path.join(args.clips_dir, 'tiles.jsonl')
    records = load_records(manifest, args.clips_dir)
    n = 0
    for rec in records:
        mot = rec.get('motion')
        if not mot:
            logging.warning(f'no motion field for {rec["clip"]} - run --apply-manifest first')
            continue
        inject_suffix(rec['sidecar'], mot['score'])
        n += 1
    logging.info(f'injected " motion score: N." into {n}/{len(records)} sidecars')
    return 0 if n == len(records) else 1


def report(args):
    """Distribution summary over the scores jsonl."""
    recs = [json.loads(l) for l in open(args.scores, encoding='utf-8') if l.strip()]
    recs = [r for r in recs if not r.get('error')]
    for key in ('farneback_mean', 'raft_mean'):
        vals = np.array([r[key] for r in recs if key in r])
        if not len(vals):
            continue
        qs = np.percentile(vals, [1, 5, 25, 50, 75, 95, 99])
        logging.info(f'{key}: n={len(vals)} min={vals.min():.3f} p1={qs[0]:.3f} p5={qs[1]:.3f} '
                     f'p25={qs[2]:.3f} med={qs[3]:.3f} p75={qs[4]:.3f} p95={qs[5]:.3f} '
                     f'p99={qs[6]:.3f} max={vals.max():.3f} mean={vals.mean():.3f}')
        if key.startswith(args.compare_by or 'x'):
            ints = {}
            for m in ('floor', 'round', 'round_min1'):
                sc = np.array([to_score(v, m) for v in vals])
                ints[m] = (int(sc.min()), int(sc.max()), len(set(sc.tolist())))
            logging.info(f'  integer scores under modes (min,max,distinct): {ints}')
    return 0


def build_argparser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--clips-dir', required=True, help='dataset directory (cuts_to_json output)')
    ap.add_argument('--manifest', default=None, help='tiles.jsonl (default <clips-dir>/tiles.jsonl)')
    ap.add_argument('--scores', default=None, help='motion_scores.jsonl (default <clips-dir>/motion_scores.jsonl)')
    ap.add_argument('--out', default=None, help='--measure output (defaults to --scores path)')
    ap.add_argument('--estimator', choices=('farneback', 'raft', 'both'), default='both')
    ap.add_argument('--window-frames', type=int, default=0, help='override content window width (default: infer from manifest)')
    ap.add_argument('--procs', type=int, default=4, help='worker processes (farneback only)')
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--score-mode', choices=('floor', 'round', 'round_min1'), default='round_min1',
                    help='how measured mean maps to the integer token (official is floor)')
    ap.add_argument('--apply-estimator', choices=('farneback', 'raft'), default='raft',
                    help='which measured value --apply-manifest records')
    ap.add_argument('--measure', action='store_true')
    ap.add_argument('--apply-manifest', action='store_true')
    ap.add_argument('--inject-suffix', action='store_true')
    ap.add_argument('--report', action='store_true')
    ap.add_argument('--compare-by', choices=('farneback', 'raft'), default=None, help='report: show int mappings for this estimator')
    return ap


def main(argv=None):
    args = build_argparser().parse_args(argv)
    args.scores = args.scores or os.path.join(args.clips_dir, 'motion_scores.jsonl')
    args.out = args.out or args.scores
    args.manifest = args.manifest or os.path.join(args.clips_dir, 'tiles.jsonl')
    did = False
    if args.measure:
        did = True; return stage_measure(args)
    if args.report:
        did = True
    if args.apply_manifest:
        did = True
        rc = stage_apply(args)
        if rc:
            return rc
    if args.inject_suffix:
        did = True
        rc = stage_inject(args)
        if rc:
            return rc
    if args.report:
        rc = report(args)
        if rc:
            return rc
    if not did:
        raise SystemExit('nothing to do: pass --measure / --apply-manifest / --inject-suffix / --report')
    return 0


if __name__ == '__main__':
    sys.exit(main())
