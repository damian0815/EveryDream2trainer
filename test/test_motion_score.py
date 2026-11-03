"""Unit tests for scripts/motion_score.py (bd EveryDream2trainer-1pb).

CPU only. The RAFT path and real decode are exercised by the acceptance run,
not here (no GPU/model download in unit tests).
"""
import json
import os
import pathlib
import sys
import tempfile
import unittest
from unittest.mock import patch

import cv2
import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent / 'scripts'))
import motion_score as ms  # noqa: E402


def _translated_pair(shift_px, size=(320, 576)):
    """Mildly-textured noise shifted horizontally by shift_px. Blur must be
    gentle: Farneback (winsize=21) collapses on near-flat gradients (measured
    ~0.01 for sigma=8 blur) - part of why we compare it against RAFT on tiles."""
    rng = np.random.default_rng(3)
    noise = rng.normal(0, 60, size).astype(np.float32)
    img = np.clip(cv2.GaussianBlur(noise, (5, 5), 1.5), 0, 255).astype(np.uint8)
    img = np.clip(img, 0, 255).astype(np.uint8)
    shift = int(round(shift_px))
    padded = np.pad(img[:, :], ((0, 0), (0, shift)), mode='edge')
    second = padded[:, shift:shift + img.shape[1]]
    # frames are (H, W, 3) RGB as decode_sampled_frames returns
    a = np.dstack([img] * 3)
    b = np.dstack([second] * 3)
    return a, b


class TestPlan(unittest.TestCase):
    def test_half_second_grid_at_24fps(self):
        offs = ms.plan_frame_offsets(122, 24.0)
        self.assertEqual(offs[0], 0)
        self.assertEqual(offs[1], 12)                    # round(0.5 * 24) = 12
        self.assertEqual(offs, list(range(0, 123, 12)))  # 0..120 inclusive
        self.assertEqual(len(offs), 11)

    def test_pair_count_matches_paper(self):
        # paper: "select frames ... every 0.5 seconds" over a 5.06 s window -> 10 pairs
        offs = ms.plan_frame_offsets(122, 24.0)
        self.assertEqual(len(offs) - 1, 10)


class TestFarneback(unittest.TestCase):
    def test_recovers_known_translation(self):
        a, b = _translated_pair(4)
        mag = ms.farneback_magnitude(a, b)
        self.assertAlmostEqual(mag, 4.0, delta=1.5)

    def test_identical_frames_near_zero(self):
        a, _ = _translated_pair(0)
        self.assertLess(ms.farneback_magnitude(a, a), 0.05)


class TestScoreMapping(unittest.TestCase):
    def test_modes(self):
        self.assertEqual(ms.to_score(4.9, 'floor'), 4)
        self.assertEqual(ms.to_score(4.9, 'round'), 5)
        self.assertEqual(ms.to_score(0.3, 'floor'), 0)
        self.assertEqual(ms.to_score(0.3, 'round_min1'), 1)   # stays in official >=1 band
        self.assertEqual(ms.to_score(2.5, 'round'), 2)        # banker's rounding
        with self.assertRaises(ValueError):
            ms.to_score(1.0, 'nope')


class TestSuffixInjection(unittest.TestCase):
    def _sidecar(self, tmp, caption):
        p = os.path.join(tmp, 't.json')
        with open(p, 'w') as f:
            json.dump({'caption': caption, 'start_time': 1.0, 'end_time': 6.0}, f)
        return p

    def test_appends_official_format(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = self._sidecar(tmp, 'A rider holds position.')
            cap = ms.inject_suffix(p, 3)
            self.assertEqual(cap, 'A rider holds position. motion score: 3.')
            d = json.load(open(p))
            self.assertEqual(d['start_time'], 1.0)

    def test_idempotent_replace_not_double(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = self._sidecar(tmp, 'A rider holds position. motion score: 30.')
            cap = ms.inject_suffix(p, 4)
            self.assertEqual(cap.count('motion score'), 1)
            self.assertEqual(cap, 'A rider holds position. motion score: 4.')

    def test_strip_handles_spacing_variants(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = self._sidecar(tmp, 'Scene.   Motion Score: 7')   # no trailing dot, caps
            cap = ms.inject_suffix(p, 2)
            self.assertEqual(cap, 'Scene. motion score: 2.')


class TestApplyManifestStage(unittest.TestCase):
    def _dataset(self, tmp):
        clips = []
        for i in range(2):
            clip = os.path.join(tmp, f'c{i}.mp4')
            side = os.path.join(tmp, f'c{i}.json')
            open(clip, 'w').close()
            with open(side, 'w') as f:
                json.dump({'caption': f'caption {i}', 'start_time': i, 'end_time': i + 5}, f)
            clips.append((clip, side))
        manifest = os.path.join(tmp, 'tiles.jsonl')
        with open(manifest, 'w') as f:
            for clip, side in clips:
                f.write(json.dumps({'clip': clip, 'sidecar': side, 'content_frames': [0, 122]}) + '\n')
        scores = os.path.join(tmp, 'motion_scores.jsonl')
        with open(scores, 'w') as f:
            f.write(json.dumps({'clip': clips[0][0], 'raft_mean': 2.6, 'raft_max_pair': 3.0,
                                'farneback_mean': 1.1, 'farneback_max_pair': 1.5}) + '\n')
            f.write(json.dumps({'clip': clips[1][0], 'error': 'bad tile'}) + '\n')
        return manifest, scores, clips

    def test_apply_writes_motion_field_and_skips_missing(self):
        with tempfile.TemporaryDirectory() as tmp:
            manifest, scores, clips = self._dataset(tmp)
            args = ms.build_argparser().parse_args(
                ['--clips-dir', tmp, '--apply-manifest', '--scores', scores])
            args.manifest = manifest
            rc = ms.stage_apply(args)
            self.assertEqual(rc, 1)   # one tile missing scores -> nonzero
            recs = [json.loads(l) for l in open(manifest)]
            self.assertIn('motion', recs[0])
            self.assertEqual(recs[0]['motion']['score'], 3)  # round_min1 of 2.6
            self.assertNotIn('motion', recs[1])

    def test_inject_stage_uses_motion_field(self):
        with tempfile.TemporaryDirectory() as tmp:
            manifest, scores, clips = self._dataset(tmp)
            args = ms.build_argparser().parse_args(
                ['--clips-dir', tmp, '--apply-manifest', '--scores', scores])
            args.manifest = manifest
            ms.stage_apply(args)
            args2 = ms.build_argparser().parse_args(
                ['--clips-dir', tmp, '--inject-suffix'])
            args2.manifest = manifest
            args2.clips_dir = tmp
            rc = ms.stage_inject(args2)
            self.assertEqual(rc, 1)  # only 1 of 2 tiles had motion
            d = json.load(open(clips[0][1]))
            self.assertEqual(d['caption'], 'caption 0 motion score: 3.')


if __name__ == '__main__':
    unittest.main()
