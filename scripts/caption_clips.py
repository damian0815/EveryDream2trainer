#!/usr/bin/env python3
"""Caption every tile of a cuts_to_json dataset with a local OpenAI-compatible VLM.

See bead EveryDream2trainer-l87. Reads the tiles.jsonl manifest written by
scripts/cuts_to_json.py, samples 3 frames from each tile's CONTENT window
([F, F+step] in frame indices — NOT start_time..end_time, which begins 1 s
early to absorb the trainer's always-start-1s-in skip), POSTs them to a local
vision endpoint, and writes the description into the tile's JSON sidecar
caption field (atomic replace; start_time/end_time keys preserved exactly).

Hygiene enforced before writing (see issue): strip quotes/whitespace, collapse
newlines, drop any VLM-echoed "motion score:" suffix (data/every_dream.py:173
keys off its absence), warn on sentence counts != 10, cap length at
DEFAULT_MAX_CAPTION_LENGTH by truncating at sentence boundaries.

Idempotent: tiles whose sidecar already holds a real caption are skipped
unless --force. Exit code non-zero if any tile failed.

--rewrite mode (bd EveryDream2trainer-90c) is a text-only second pass: the
existing caption is sent back to the endpoint with a copy-edit prompt (default
P1) that strips "three frames" frame-talk; the pre-rewrite caption is stashed
in the sidecar as caption_original once (ignored by ImageConfig.from_dict) and
its presence marks a tile as done, so the pass is resumable too.
"""
import argparse
import base64
import io
import json
import logging
import os
import re
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from fractions import Fraction

import av
import requests
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from data.dataset import DEFAULT_MAX_CAPTION_LENGTH  # noqa: E402

logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')

DEFAULT_BASE_URL = 'http://localhost:18081'
DEFAULT_PROMPT = ("these are 3 frames from a film. describe what is in them, including "
                  "lighting, color, composition, subject, background, foreground, and "
                  "any other notable features. write 10 sentences in total.")
# bd EveryDream2trainer-90c: text-only rewrite pass. Hybrid strategy picked by the
# user after the smoke census: class A captions (cross-frame comparison is
# load-bearing, 61% of corpus) get a merge-capable rules+example prompt; class B
# captions (incidental frame-talk) get the P1 minimal copy-edit.
DEFAULT_REWRITE_PROMPT = (
    "You are editing a caption for a short film clip. In the draft below the writer mistakenly "
    "referred to three sampled still frames as separate pictures. Correct only those references: "
    "rewrite the affected sentences so the caption describes ONE continuous clip. Change nothing "
    "else - keep every visual detail, phrase, and roughly the same sentence count. The finished "
    "caption must never mention frames, images, stills, or the drafting process. Reply with the "
    "corrected caption and nothing else.\n\nDraft: {caption}")
DEFAULT_MERGE_PROMPT = (
    "Rewrite the video-clip caption below so it describes one continuous shot.\n\n"
    "Rules:\n"
    "- Never write these phrases or variants of them: \"all three frames\", \"in the first "
    "frame\", \"in the second frame\", \"these images\", \"consistent across the frames\", "
    "\"here is a description\".\n"
    "- When the draft says the frames show the same thing, describe that scene once instead.\n"
    "- Do not add, remove, or guess any visual detail; only rephrase and merge.\n"
    "- About 10 sentences, present tense. Output only the caption text.\n\n"
    "Example:\n"
    "Draft: All three frames show a rider on a white horse before a stone archway. The framing "
    "barely changes. They appear nearly identical.\n"
    "Caption: A rider on a white horse holds position before a weathered stone archway. The "
    "scene stays nearly fixed throughout, with only the faintest shift in posture. Sunlit stone "
    "and the pale coat dominate the palette.\n\n"
    "Draft: {caption}\n"
    "Caption:")

# Class A: comparisons/duplicate observations that P1's copy-edit constraint cannot
# fix by construction (measured on the 963 original captions).
CLASS_A_PATTERN = re.compile(
    r'all three (?:frames|images|stills|of the)|'
    r'(?:first|second|third) frame|'
    r'(?:they|these|both) are (?:nearly |almost |visually |sequentially )?(?:identical|similar|the same|sequential|consistent)|'
    r'(?:slight|subtle|minor|noticeable) (?:changes?|differences?|variations?|shifts?) (?:between|across|among)|'
    r'(?:consistent|identical|similar)(?:ity)? (?:across|between|throughout) (?:the )?(?:frames|images|stills)|'
    r'comparison|compared to|in contrast', re.I)


def classify_caption(caption):
    return 'A' if CLASS_A_PATTERN.search(caption) else 'B'
PRE_ROLL_SECONDS = 1.0          # must match cuts_to_json (trainer start-index skip)
SAMPLE_FRACTIONS = (0.15, 0.50, 0.85)
JPEG_QUALITY = 92
JPEG_MAX_EDGE = 1024
MOTION_SCORE_PHRASE = 'motion score:'

# Frame-talk leak patterns, measured across the 963 original captions (bd-90c census).
LEAK_PATTERNS = {
    'meta_intro':     re.compile(r'^\s*(here is|below is|this (?:is|describes)|the (?:following|images))', re.I),
    'three_frames':   re.compile(r'\b(three|these|those|both|each|every|all)\s+(?:of\s+the\s+)?(?:frames|images|stills|pictures|photos|shots)\b', re.I),
    'frame_ordinal':  re.compile(r'\b(?:first|second|third|final|last)\s+(?:frame|image|still)\b', re.I),
    'between_frames': re.compile(r'\b(?:across|between|among|compared to|relative to)\s+(?:the\s+)?(?:frames|images|stills|shots)\b', re.I),
    'the_frame':      re.compile(r'\b(?:the|this|same)\s+(?:frame|image|still|photo)\b', re.I),
}


def leak_phrases(caption):
    """Names of the frame-talk patterns still present in a caption."""
    return [name for name, rx in LEAK_PATTERNS.items() if rx.search(caption)]


# --- frame sampling -----------------------------------------------------------
def sample_times(record):
    """Absolute seconds for the 3 sampled frames inside the tile content window.

    content window = [start_time + PRE_ROLL, end_time]; sample at 15/50/85 percent.
    """
    cs = record['start_time'] + PRE_ROLL_SECONDS
    ce = record['end_time']
    return [cs + f * (ce - cs) for f in SAMPLE_FRACTIONS]


def _decode_at(container, stream, target_sec):
    """First decoded frame with pts >= target_sec (backward keyframe seek first;
    the pts filter discards pre-roll frames, per the pattern in video_train_item)."""
    offset = int(Fraction(target_sec).limit_denominator(10 ** 6) / Fraction(stream.time_base)) - 1
    container.seek(offset, stream=stream)
    stream.codec_context.flush_buffers()
    for packet in container.demux(stream):
        try:
            frames = packet.decode()
        except Exception:
            continue
        for frame in frames:
            if frame.pts is None:
                continue
            if float(frame.pts * stream.time_base) >= target_sec:
                return frame
    # frames delayed in the decoder at EOF (B-frames)
    try:
        for frame in container.decode(stream):
            if frame.pts is None:
                continue
            if float(frame.pts * stream.time_base) >= target_sec:
                return frame
    except Exception:
        pass
    return None


def grab_frames(clip_path, record):
    """Return list of 3 (H, W, 3) uint8 arrays from the tile content window."""
    targets = sample_times(record)
    container = av.open(clip_path, options={'fflags': 'ignidx', 'err_detect': 'ignore_err'})
    try:
        stream = container.streams.video[0]
        frames = []
        for t in targets:
            frame = _decode_at(container, stream, t)
            if frame is None:
                raise RuntimeError(f'no frame at {t:.3f}s in {clip_path}')
            frames.append(frame.to_ndarray(format='rgb24'))
        return frames
    finally:
        container.close()


def frame_to_jpeg_b64(arr):
    img = Image.fromarray(arr)
    if max(img.size) > JPEG_MAX_EDGE:
        img.thumbnail((JPEG_MAX_EDGE, JPEG_MAX_EDGE), Image.LANCZOS)
    buf = io.BytesIO()
    img.save(buf, format='JPEG', quality=JPEG_QUALITY)
    return base64.b64encode(buf.getvalue()).decode('ascii')


# --- caption hygiene ----------------------------------------------------------
def split_sentences(text):
    return [s for s in (p.strip() for p in re.split(r'(?<=[!.?])\s+', text)) if s]


def clean_caption(raw, max_len=DEFAULT_MAX_CAPTION_LENGTH):
    """Apply the sidecar hygiene rules. Returns (caption, warnings)."""
    warnings = []
    text = raw.strip().strip('"\'"\'').strip()
    text = re.sub(r'\s+', ' ', text)
    if MOTION_SCORE_PHRASE in text.lower():
        cut = text.lower().index(MOTION_SCORE_PHRASE)
        text = text[:cut].rstrip().rstrip('"\'')
        warnings.append('stripped VLM-echoed "motion score:" suffix')
    sentences = split_sentences(text)
    if len(sentences) != 10:
        warnings.append(f'sentence count {len(sentences)} != 10')
    if len(text) > max_len:
        kept, used = [], 0
        for s in sentences:
            extra = len(s) + (1 if kept else 0)
            if used + extra > max_len:
                break
            kept.append(s)
            used += extra
        text = ' '.join(kept)
        warnings.append(f'truncated to {len(text)} chars at sentence boundary')
    return text, warnings


# --- endpoint -----------------------------------------------------------------
def probe_model(base_url, timeout):
    """Return (ok, model_name_or_reason). Accepts OpenAI ({data:[...]}) and
    LM Studio ({models:[...]}) shapes of /v1/models."""
    try:
        resp = requests.get(f'{base_url}/v1/models', timeout=timeout)
        resp.raise_for_status()
        blob = resp.json()
        entries = blob.get('data') or blob.get('models') or []
        models = [(e.get('id') or e.get('name') or e.get('model')) for e in entries]
        models = [m for m in models if m]
        if not models:
            return False, 'endpoint returned no models'
        return True, models[0]
    except requests.exceptions.ConnectionError:
        return False, f'cannot reach {base_url} (is the VLM server running?)'
    except Exception as exc:  # noqa: BLE001
        return False, f'{base_url} unreachable: {exc}'


def build_payload(model, prompt, jpeg_b64_list, temperature):
    content = [{'type': 'text', 'text': prompt}]
    content += [{'type': 'image_url', 'image_url': {'url': f'data:image/jpeg;base64,{b64}'}}
                for b64 in jpeg_b64_list]
    return {'model': model, 'temperature': temperature,
            'messages': [{'role': 'user', 'content': content}]}


def build_rewrite_payload(model, prompt, caption, temperature):
    """Text-only request: the draft caption interpolated into the rewrite prompt."""
    return {'model': model, 'temperature': temperature,
            'messages': [{'role': 'user',
                          'content': prompt.replace('{caption}', caption)}]}


def request_caption(base_url, api_key, payload, timeout, retries, backoff=2.0):
    last_err = None
    for attempt in range(retries + 1):
        try:
            headers = {'Authorization': f'Bearer {api_key}'} if api_key else {}
            resp = requests.post(f'{base_url}/v1/chat/completions', json=payload,
                                 headers=headers, timeout=timeout)
            if resp.status_code >= 500:
                raise requests.exceptions.HTTPError(f'HTTP {resp.status_code}', response=resp)
            resp.raise_for_status()
            return resp.json()['choices'][0]['message']['content']
        except (requests.exceptions.HTTPError, requests.exceptions.Timeout,
                requests.exceptions.ConnectionError) as exc:
            last_err = exc
            if attempt < retries:
                time.sleep(backoff * (attempt + 1))
    raise RuntimeError(f'caption request failed after {retries + 1} attempts: {last_err}')


# --- sidecar ------------------------------------------------------------------
def needs_caption(sidecar_path, placeholder, force):
    if force or not os.path.exists(sidecar_path):
        return True
    try:
        with open(sidecar_path, encoding='utf-8') as f:
            data = json.load(f)
    except Exception:  # noqa: BLE001
        return True
    cap = (data.get('caption') or '').strip()
    return not cap or cap == placeholder


def _atomic_write_json(path, data):
    tmp_fd, tmp_path = tempfile.mkstemp(dir=os.path.dirname(path), suffix='.tmp')
    try:
        with os.fdopen(tmp_fd, 'w', encoding='utf-8') as f:
            json.dump(data, f)
        os.replace(tmp_path, path)
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)


def write_caption(sidecar_path, caption):
    """Update only the caption field; preserve every other key. Atomic replace."""
    with open(sidecar_path, encoding='utf-8') as f:
        data = json.load(f)
    data['caption'] = caption
    _atomic_write_json(sidecar_path, data)


def write_rewrite(sidecar_path, caption):
    """Rewrite mode: stash the pre-rewrite caption under caption_original once
    (rollback/diff), then replace caption. ImageConfig.from_dict ignores
    unknown keys, so the trainer never sees the extra field."""
    with open(sidecar_path, encoding='utf-8') as f:
        data = json.load(f)
    data.setdefault('caption_original', data.get('caption', ''))
    data['caption'] = caption
    _atomic_write_json(sidecar_path, data)


# --- per-tile driver ----------------------------------------------------------
def caption_tile(record, args, model, jpeg_out_dir=None):
    sidecar = record['sidecar']
    if not args.force and not args.dry_run and not needs_caption(sidecar, args.placeholder, args.force):
        return {'tile': record['clip'], 'status': 'skipped'}

    frames = grab_frames(record['clip'], record)

    if args.dry_run:
        paths = []
        for i, arr in enumerate(frames):
            p = os.path.join(jpeg_out_dir, f"{os.path.splitext(os.path.basename(record['clip']))[0]}_{i}.jpg")
            Image.fromarray(arr).save(p, format='JPEG', quality=JPEG_QUALITY)
            paths.append(p)
        payload = build_payload(model or 'MODEL', args.prompt,
                                [frame_to_jpeg_b64(a) for a in frames], args.temperature)
        return {'tile': record['clip'], 'status': 'dry-run', 'frame_paths': paths, 'payload': payload}

    b64s = [frame_to_jpeg_b64(a) for a in frames]
    payload = build_payload(model, args.prompt, b64s, args.temperature)
    t0 = time.perf_counter()
    raw = request_caption(args.base_url, args.api_key, payload, args.timeout, args.retries)
    latency = time.perf_counter() - t0
    caption, warns = clean_caption(raw, max_len=args.max_caption_length)
    for w in warns:
        logging.warning(f'{os.path.basename(sidecar)}: {w}')
    write_caption(sidecar, caption)
    return {'tile': record['clip'], 'status': 'filled', 'latency_s': latency, 'warnings': warns}


def rewrite_tile(record, args, model):
    """bd-90c rewrite pass: text-only LLM request that strips frame-talk from the
    existing caption. Idempotent: presence of caption_original marks done work."""
    sidecar = record['sidecar']
    if not os.path.exists(sidecar):
        raise RuntimeError(f'missing sidecar: {sidecar}')
    with open(sidecar, encoding='utf-8') as f:
        data = json.load(f)
    draft = (data.get('caption') or '').strip()
    if not draft or draft == args.placeholder:
        raise RuntimeError(f'no real caption to rewrite: {sidecar}')
    if 'caption_original' in data and not args.force:
        return {'tile': record['clip'], 'status': 'skipped'}

    cls = classify_caption(draft)
    prompt = args.rewrite_merge_prompt if cls == 'A' else args.rewrite_prompt
    payload = build_rewrite_payload(model or 'MODEL', prompt, draft, args.temperature)
    if args.dry_run:
        return {'tile': record['clip'], 'status': 'dry-run', 'payload': payload, 'class': cls}

    t0 = time.perf_counter()
    raw = request_caption(args.base_url, args.api_key, payload, args.timeout, args.retries)
    latency = time.perf_counter() - t0
    caption, warns = clean_caption(raw, max_len=args.max_caption_length)
    leaks = leak_phrases(caption)
    if leaks:
        warns.append(f'residual frame-talk: {",".join(leaks)}')
    for w in warns:
        logging.warning(f'{os.path.basename(sidecar)}: {w}')
    write_rewrite(sidecar, caption)
    return {'tile': record['clip'], 'status': 'rewritten', 'latency_s': latency,
            'warnings': warns, 'leaks': leaks, 'class': cls}


def load_manifest(manifest_path, clips_dir):
    records = []
    with open(manifest_path, encoding='utf-8') as f:
        for line in f:
            if not line.strip():
                continue
            rec = json.loads(line)
            # sidecar/clip recorded absolute by cuts_to_json; allow relocating
            rec['clip'] = os.path.join(clips_dir, os.path.basename(rec['clip']))
            rec['sidecar'] = os.path.join(clips_dir, os.path.basename(rec['sidecar']))
            records.append(rec)
    return records


# --- main ---------------------------------------------------------------------
def build_argparser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--manifest', default=None, help='tiles.jsonl (default: <clips-dir>/tiles.jsonl)')
    ap.add_argument('--clips-dir', required=True, help='dataset directory written by cuts_to_json.py')
    ap.add_argument('--base-url', default=DEFAULT_BASE_URL)
    ap.add_argument('--api-key', default='', help='Bearer token if the server requires one')
    ap.add_argument('--model', default=None, help='model id (default: auto-pick from /v1/models)')
    ap.add_argument('--prompt', default=DEFAULT_PROMPT, help='verbatim default per the issue; override at will')
    ap.add_argument('--rewrite', action='store_true',
                    help='text-only pass: strip frame-talk from existing captions (hybrid: class A -> merge prompt, class B -> copy-edit)')
    ap.add_argument('--rewrite-prompt', default=DEFAULT_REWRITE_PROMPT,
                    help='class-B copy-edit template; {caption} is replaced with the draft (use with --rewrite)')
    ap.add_argument('--rewrite-merge-prompt', default=DEFAULT_MERGE_PROMPT,
                    help='class-A merge template; {caption} is replaced with the draft (use with --rewrite)')
    ap.add_argument('--placeholder', default='a film still',
                    help='caption value written by cuts_to_json that still needs filling')
    ap.add_argument('--temperature', type=float, default=0.4)
    ap.add_argument('--timeout', type=float, default=120.0)
    ap.add_argument('--retries', type=int, default=2, help='extra attempts on 5xx/timeout/connection errors')
    ap.add_argument('--workers', type=int, default=1, help='concurrent requests (local servers: keep at 1)')
    ap.add_argument('--limit', type=int, default=0, help='caption at most N tiles (smoke tests)')
    ap.add_argument('--force', action='store_true', help='recaption tiles that already have a real caption')
    ap.add_argument('--dry-run', action='store_true',
                    help='print request payload for one tile (plus frame paths in caption mode); no POST')
    ap.add_argument('--max-caption-length', type=int, default=DEFAULT_MAX_CAPTION_LENGTH)
    return ap


def main(argv=None):
    args = build_argparser().parse_args(argv)
    manifest = args.manifest or os.path.join(args.clips_dir, 'tiles.jsonl')
    records = load_manifest(manifest, args.clips_dir)
    tile_fn = rewrite_tile if args.rewrite else caption_tile

    if args.dry_run:
        rec = records[0]
        logging.info(f"dry-run for tile {rec['clip']} (content frames {rec['content_frames']})")
        if args.rewrite:
            result = rewrite_tile(rec, args, args.model)
            print(f"class: {result.get('class')}")
            print(json.dumps(result['payload'], indent=2))
            return 0
        with tempfile.TemporaryDirectory(prefix='caption_dryrun_') as jd:
            result = caption_tile(rec, args, args.model, jpeg_out_dir=jd)
            payload = dict(result['payload'])
            payload['messages'] = [dict(payload['messages'][0])]
            content = list(payload['messages'][0]['content'])
            for item in content:
                if item.get('type') == 'image_url':
                    url = item['image_url']['url']
                    item['image_url'] = {'url': f'{url[:30]}...<{len(url)} chars total>'}
            payload['messages'][0]['content'] = content
            print(json.dumps(payload, indent=2))
            print('sampled frame paths:')
            for p in result['frame_paths']:
                print(f'  {p}')
        return 0

    ok, info = probe_model(args.base_url, timeout=10.0)
    if not ok:
        raise SystemExit(f'VLM endpoint unavailable: {info}')
    model = args.model or info
    logging.info(f'using model: {model}')

    if args.limit:
        records = records[:args.limit]

    filled = skipped = failed = leak_tiles = 0
    cls_counts = {'A': 0, 'B': 0}
    failures = []
    lat_total = lat_n = 0.0
    lock = threading.Lock()

    def report(res):
        nonlocal filled, skipped, failed, leak_tiles, lat_total, lat_n
        with lock:
            if res['status'] in ('filled', 'rewritten'):
                filled += 1
                lat_total += res['latency_s']
                lat_n += 1
                if res.get('leaks'):
                    leak_tiles += 1
                if res.get('class') in cls_counts:
                    cls_counts[res['class']] += 1
            elif res['status'] == 'skipped':
                skipped += 1
            if filled + skipped + failed < len(records):
                step = filled + skipped + failed
                logging.info(f'[{step}/{len(records)}] filled={filled} skipped={skipped} '
                             f'failed={failed} mean_latency={lat_total / max(lat_n, 1):.1f}s')

    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        futures = {pool.submit(tile_fn, rec, args, model): rec for rec in records}
        for fut in as_completed(futures):
            rec = futures[fut]
            try:
                report(fut.result())
            except Exception as exc:  # noqa: BLE001
                failed += 1
                failures.append((rec['clip'], str(exc)))
                logging.error(f'{rec["clip"]}: {exc}')

    logging.info(f'done: filled={filled} skipped={skipped} failed={failed}')
    if args.rewrite:
        logging.info(f'classes rewritten: A(merge)={cls_counts["A"]} B(copy-edit)={cls_counts["B"]}; '
                     f'residual frame-talk in {leak_tiles}/{filled} rewritten tiles')
    if failures:
        print('failed tiles:', file=sys.stderr)
        for path, err in failures:
            print(f'  {path}: {err}', file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())
