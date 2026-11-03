#!/usr/bin/env python3
"""Tile frame-range cuts from one video into per-tile clips with JSON sidecars.

See bead EveryDream2trainer-d1j for the full design. In short:

Input  : one source video, one cuts JSON (flat list of [start_frame, end_frame]
         half-open frame pairs), one output directory.
Output : for every training *tile* a hardlink of the source video plus a JSON
         sidecar ``{"caption", "start_time", "end_time"}`` that
         ``data/dataset.py`` ``ImageConfig.from_dict`` consumes, and a
         machine-readable JSONL manifest the captioning script reads.

The source is *never* re-encoded or copied when it can be hardlinked. A long
film is reused in-place: each tile's sidecar just names a time window into the
whole file, which is what ``data/video_train_item.py`` decodes (now seeked;
see bead EveryDream2trainer-0l6).
"""
import argparse
import errno
import fractions
import json
import logging
import os
import shutil
import subprocess

logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')

# --- trainer constants (kept in sync with data/video_train_item.py) -----------
TRAIN_NUM_FRAMES = 81            # --video_frames default in train_sana.py
TRAIN_NATIVE_FPS = 16.0          # sana video model native fps
# The trainer "always starts 1s into the clip" (video_train_item.py line 202):
# the sidecar start_time therefore sits 1.0s *before* the intended content.
PRE_ROLL_SECONDS = 1.0

VIDEO_EXTENSIONS = {'.mp4', '.webm', '.avi', '.mov', '.m4v'}


def window_seconds(train_num_frames=TRAIN_NUM_FRAMES, train_native_fps=TRAIN_NATIVE_FPS):
    return train_num_frames / train_native_fps


def step_frames(avg_fps, train_num_frames=TRAIN_NUM_FRAMES, train_native_fps=TRAIN_NATIVE_FPS):
    """Source frames per tile. Uses Python banker rounding to match the trainer's
    ``round(train_duration_seconds * avg_fps)`` bit for bit (121.5 -> 122 at 24fps)."""
    return round(window_seconds(train_num_frames, train_native_fps) * avg_fps)


def skip_frames(avg_fps, seconds=PRE_ROLL_SECONDS):
    """Source frames the trainer discards after start_time (round(1.0*avg_fps)=24 @24fps)."""
    return round(seconds * avg_fps)


# --- probing ------------------------------------------------------------------
def probe(path, ffprobe='ffprobe'):
    """Return dict with avg_fps (Fraction), r_fps (Fraction), time_base (Fraction),
    nb_frames (int), start_time (Fraction), and first-frame pts offset (int ticks).

    Uses integer frame pts + stream time_base (never ``pts_time``: ffprobe rounds it
    to 6 decimals and rounding a hair upward makes the first intended frame drop out
    of the trainer's ``pts < start_time`` filter)."""
    stream_out = _ffprobe([
        ffprobe, '-v', 'error', '-select_streams', 'v:0',
        '-show_entries', 'stream=avg_frame_rate,r_frame_rate,nb_frames,time_base,start_time',
        '-of', 'json', path,
    ])
    stream = stream_out['streams'][0]
    avg_fps = _as_fraction(stream['avg_frame_rate'])
    r_fps = _as_fraction(stream['r_frame_rate']) if stream.get('r_frame_rate') else avg_fps
    time_base = _as_fraction(stream['time_base'])
    nb_frames = int(stream.get('nb_frames') or 0)
    stream_start = _as_fraction(stream.get('start_time', '0')) if stream.get('start_time') else fractions.Fraction(0)

    # Full integer pts table, demux-only (fast: ~2.3s for a 105k-frame film).
    # Packet pts == frame presentation pts; sort to display order so index N
    # is frame N, exactly the sequence video_train_item.py line 156 computes.
    pts_table = read_pts_table(path, ffprobe)
    if nb_frames == 0 and pts_table:
        nb_frames = len(pts_table)
    return {
        'avg_fps': avg_fps, 'r_fps': r_fps, 'time_base': time_base,
        'nb_frames': nb_frames, 'stream_start': stream_start,
        'first_pts': pts_table[0] if pts_table else None,
        'pts_table': pts_table,
    }


def read_pts_table(path, ffprobe='ffprobe'):
    """Sorted integer pts of every video packet (display-order frame table)."""
    res = subprocess.run([
        ffprobe, '-v', 'error', '-select_streams', 'v:0',
        '-show_entries', 'packet=pts', '-of', 'csv=p=0', path,
    ], capture_output=True, text=True, check=True)
    pts = [int(line) for line in res.stdout.splitlines() if line.strip() not in ('', 'N/A')]
    pts.sort()
    return pts


def _ffprobe(cmd):
    try:
        res = subprocess.run(cmd, capture_output=True, text=True, check=True)
    except FileNotFoundError:
        raise SystemExit(f"ffprobe not found (tried '{cmd[0]}'); install ffmpeg.")
    except subprocess.CalledProcessError as e:
        raise SystemExit(f"ffprobe failed: {e.stderr.strip() or e}")
    return json.loads(res.stdout or '{}')


def _as_fraction(value):
    if isinstance(value, fractions.Fraction):
        return value
    return fractions.Fraction(str(value))


def frame_to_seconds(frame_index, probe_info):
    """Seconds for frame index N, bit-for-bit like video_train_item.py line 156:
    ``float(frame.pts * stream.time_base)`` with the real integer pts from the
    demuxed table (never pts_time: ffprobe's 6-decimal rounding can push a
    boundary just past the trainer's ``pts < start_time`` filter and silently
    drop the intended first frame)."""
    table = probe_info.get('pts_table')
    if table is None or frame_index >= len(table):
        return None
    return float(table[frame_index] * probe_info['time_base'])


def cfr_uniformity(probe_info):
    """(is_cfr, stride, fraction_of_uniform_deltas) computed from the pts table.

    Tiling assumes frame-index windows map to equal time windows; a genuinely
    CFR source (like the pomegranates film: 512 ticks/frame) satisfies this
    exactly. VFR sources still produce sidecars whose start/end times are the
    *actual* pts of the boundary frames, but the trainer's 1 s pre-roll skip
    may land a few frames off — worth a loud warning."""
    table = probe_info.get('pts_table') or []
    if len(table) < 2:
        return True, None, 1.0
    deltas = [b - a for a, b in zip(table, table[1:])]
    from collections import Counter
    stride, count = Counter(deltas).most_common(1)[0]
    return count == len(deltas), stride, count / len(deltas)


def verify_tiles(cuts_tiles, probe_info):
    """Every tile boundary frame index must exist in the pts table."""
    for (_cut_idx, F, _cs, ce) in cuts_tiles:
        if frame_to_seconds(F, probe_info) is None or frame_to_seconds(ce, probe_info) is None:
            raise SystemExit(f"tile boundary frame {ce} outside probed pts table "
                             f"(len={len(probe_info.get('pts_table') or [])})")


# --- cut validation -----------------------------------------------------------
def validate_cuts(cuts, nb_frames):
    """Normalize/validate ``[start, end)`` frame pairs. Returns (kept, dropped_clamped_msg).

    0-based, end>start, non-decreasing, last end<=nb_frames (clamped+warned).
    Gaps between cuts are preserved (never bridged)."""
    cleaned = []
    notes = []
    for i, pair in enumerate(cuts):
        s, e = int(pair[0]), int(pair[1])
        if e <= s:
            notes.append(f"cut {i}: empty/inverted ({s},{e}) dropped")
            continue
        if nb_frames and e > nb_frames:
            notes.append(f"cut {i}: end {e} > nb_frames {nb_frames}, clamped")
            e = nb_frames
            if e <= s:
                continue
        cleaned.append((s, e))
    cleaned.sort(key=lambda se: (se[0], se[1]))
    return cleaned, notes


# --- tiling -------------------------------------------------------------------
def tile_cut(fs, fe, step, min_tail_frames=0):
    """Return tile content-start frames for cut [fs,fe] given tile width *step*.

    Full tiles start at F = fs + k*step while F+step <= fe. If frames remain,
    emit one end-aligned tail tile (start fe-step) that overlaps the previous
    tile by (step - remainder) frames. With min_tail_frames=0 (default) every
    tail is emitted so no content goes untrained; raise it to skip tiny tails."""
    if fe - fs < step:
        return []
    starts = []
    f = fs
    while f + step <= fe:
        starts.append(f)
        f += step
    remainder = fe - f  # frames past the last full tile
    if remainder > 0 and remainder >= min_tail_frames:
        starts.append(fe - step)
    return starts


def build_tiles(cuts, step, min_frames=None, min_tail_frames=0):
    """Yield (cut_index, F, content_start_frame, content_end_frame) per tile."""
    if min_frames is None:
        min_frames = step
    tiles = []
    dropped = []
    for idx, (fs, fe) in enumerate(cuts):
        if fe - fs < min_frames:
            dropped.append((idx, fs, fe, fe - fs))
            continue
        starts = tile_cut(fs, fe, step, min_tail_frames)
        if not starts:
            # passed --min-frames but still shorter than one tile window
            dropped.append((idx, fs, fe, fe - fs))
            continue
        for F in starts:
            tiles.append((idx, F, F, F + step))  # content window [F, F+step]
    return tiles, dropped


# --- sidecar / hardlink -------------------------------------------------------
def tile_times(F, step, probe_info):
    start_time = frame_to_seconds(F, probe_info)
    end_time = frame_to_seconds(F + step, probe_info)
    if start_time is None or end_time is None:
        raise ValueError(f"frame {F if start_time is None else F + step} outside pts table")
    return start_time - PRE_ROLL_SECONDS, end_time


def write_sidecar(sidecar_path, caption, start_time, end_time):
    data = {"caption": caption, "start_time": start_time, "end_time": end_time}
    with open(sidecar_path, 'w', encoding='utf-8') as f:
        json.dump(data, f)
    return data


def link_source(source, dest):
    """Hardlink source->dest; on cross-volume EXDEV fall back to APFS clonefile
    (cp -c) then to a plain copy. Returns one of 'link','clone','copy'."""
    try:
        os.link(source, dest)
        return 'link'
    except OSError as e:
        if e.errno != errno.EXDEV:
            raise
    # clonefile
    try:
        subprocess.run(['cp', '-c', source, dest], check=True)
        return 'clone'
    except (subprocess.CalledProcessError, FileNotFoundError):
        pass
    shutil.copy2(source, dest)
    return 'copy'


def _clip_names(source, idx, tile_seq):
    stem = os.path.splitext(os.path.basename(source))[0]
    name = f"{stem}_{idx:04d}_{tile_seq:04d}.mp4"
    return name, os.path.splitext(name)[0] + '.json'


# --- driver -------------------------------------------------------------------
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--source', required=True, help='source video file')
    ap.add_argument('--cuts', required=True, help='JSON list of [start_frame, end_frame] pairs')
    ap.add_argument('--outdir', required=True, help='output directory (must be same volume to hardlink)')
    ap.add_argument('--caption', default='a film still', help='caption written into each sidecar (overwritten later by captioning)')
    ap.add_argument('--min-frames', type=int, default=None, help='drop cuts shorter than this (default = one tile window)')
    ap.add_argument('--min-tail-frames', type=int, default=0, help='minimum leftover frames to emit an end-aligned tail tile (default 0 = always)')
    ap.add_argument('--dry-run', action='store_true', help='do not write files; just report counts')
    ap.add_argument('--no-verify', action='store_true', help="skip the CFR-uniformity warning and tile-bounds check")
    ap.add_argument('--manifest', default=None, help='JSONL manifest path (default: <outdir>/tiles.jsonl)')
    ap.add_argument('--ffprobe', default='ffprobe', help='path to ffprobe binary')
    args = ap.parse_args(argv)

    if not os.path.isfile(args.source):
        raise SystemExit(f"source not found: {args.source}")
    ext = os.path.splitext(args.source)[1].lower()
    if ext not in VIDEO_EXTENSIONS:
        logging.warning(f"source extension '{ext}' is ignored by the trainer; use one of {sorted(VIDEO_EXTENSIONS)}")

    with open(args.cuts, encoding='utf-8') as f:
        raw_cuts = json.load(f)

    info = probe(args.source, args.ffprobe)
    avg_fps = float(info['avg_fps'])
    step = step_frames(avg_fps)
    os.makedirs(args.outdir, exist_ok=True)

    cuts, notes = validate_cuts(raw_cuts, info['nb_frames'])
    for n in notes:
        logging.warning(n)

    min_frames = args.min_frames if args.min_frames is not None else step
    tiles, dropped = build_tiles(cuts, step, min_frames=min_frames, min_tail_frames=args.min_tail_frames)

    if not args.no_verify:
        is_cfr, stride, frac = cfr_uniformity(info)
        if not is_cfr:
            logging.warning(f"source is NOT constant-frame-rate (stride {stride} covers "
                            f"{frac:.1%} of deltas): tile boundary times remain exact, but the "
                            "trainer's 1s pre-roll may land a few frames off the content window")
        verify_tiles(tiles, info)

    manifest_path = args.manifest or os.path.join(args.outdir, 'tiles.jsonl')
    link_kinds = {'link': 0, 'clone': 0, 'copy': 0}
    written = 0
    seq_per_cut = {}
    mf = None if args.dry_run else open(manifest_path, 'w', encoding='utf-8')
    try:
        for (cut_idx, F, cs, ce) in tiles:
            start_time, end_time = tile_times(F, step, info)
            tile_seq = seq_per_cut.get(cut_idx, 0)
            seq_per_cut[cut_idx] = tile_seq + 1
            clip_name, sidecar_name = _clip_names(args.source, cut_idx, tile_seq)
            clip_path = os.path.join(args.outdir, clip_name)
            sidecar_path = os.path.join(args.outdir, sidecar_name)
            record = {
                'clip': clip_path,
                'sidecar': sidecar_path,
                'cut_index': cut_idx,
                'content_frames': [cs, ce],
                'start_time': start_time,
                'end_time': end_time,
            }
            if mf is not None:
                mf.write(json.dumps(record) + '\n')
                # sidecar stem must match clip stem (Dataset.__sidecar_cfg)
                kind = link_source(args.source, clip_path)
                link_kinds[kind] += 1
                write_sidecar(sidecar_path, args.caption, start_time, end_time)
            written += 1
    finally:
        if mf is not None:
            mf.close()

    dropped_frames = sum(d[3] for d in dropped)
    covered = sum(fe - fs for fs, fe in cuts)
    logging.info(f"source fps={avg_fps} step={step} skip={skip_frames(avg_fps)} nb_frames={info['nb_frames']}")
    logging.info(f"cuts: {len(cuts)} valid, {len(dropped)} dropped (below min_frames={min_frames}), {len(tiles)} tiles")
    logging.info(f"dropped {dropped_frames} frames ({dropped_frames/covered:.1%} of covered content)")
    logging.info(f"link modes: {link_kinds}")
    logging.info(f"manifest: {manifest_path}")
    return {
        'avg_fps': avg_fps, 'step': step,
        'valid_cuts': len(cuts), 'dropped_cuts': len(dropped),
        'dropped_frames': dropped_frames, 'tiles': len(tiles), 'written': written,
    }


if __name__ == '__main__':
    main()
