"""Unit tests for scripts/cuts_to_json.py (bd EveryDream2trainer-d1j).

CPU only, no GPU, no ffmpeg: ffprobe-dependent behavior is exercised either
through synthetic probe-info dicts or by mocking subprocess.
"""
import errno
import json
import os
import pathlib
import sys
import tempfile
import unittest
from fractions import Fraction
from unittest.mock import MagicMock, patch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent / 'scripts'))
import cuts_to_json as cj  # noqa: E402


def _film_like_probe_info(nb=104816):
    """The Color of Pomegranates: 24 fps CFR, time_base 1/12288,
    512 ticks per frame exactly, first pts 0."""
    return {
        'avg_fps': Fraction(24, 1),
        'r_fps': Fraction(24, 1),
        'time_base': Fraction(1, 12288),
        'nb_frames': nb,
        'stream_start': Fraction(0),
        'first_pts': 0,
        'pts_table': [n * 512 for n in range(nb)],
    }


class TestTrainerConstants(unittest.TestCase):
    """step = round(81/16 * avg_fps) must use banker's rounding exactly like
    video_train_item.py's round(train_duration_seconds * avg_fps)."""

    def test_banker_rounding_at_24fps_yields_122(self):
        # 5.0625 * 24 = 121.5 -> round-half-to-even -> 122
        self.assertEqual(cj.window_seconds(), 5.0625)
        self.assertEqual(cj.step_frames(24.0), 122)

    def test_skip_is_24_frames_at_24fps(self):
        self.assertEqual(cj.skip_frames(24.0), 24)

    def test_step_at_other_fps_matches_trainer_round(self):
        for fps in (16.0, 25.0, 30.0, 23.976):
            self.assertEqual(
                cj.step_frames(fps),
                round(cj.window_seconds() * fps),
                f'step must be round(window_seconds * fps) like the trainer')


class TestPtsMath(unittest.TestCase):
    """pts via Fraction must equal frame/24 for the CFR film, bit for bit with
    video_train_item.py line 156: float(frame.pts * stream.time_base)."""

    def test_frame_to_seconds_equals_frame_over_fps(self):
        info = _film_like_probe_info()
        for n in (0, 1, 24, 35999, 36000, 104815):
            self.assertEqual(cj.frame_to_seconds(n, info), n / 24.0)

    def test_reproduces_line156_float_of_pts_times_time_base(self):
        info = _film_like_probe_info()
        for n in (0, 122, 36000, 104745):
            reference = float(info['pts_table'][n] * info['time_base'])
            self.assertEqual(cj.frame_to_seconds(n, info), reference)

    def test_first_pts_offset_is_respected(self):
        info = _film_like_probe_info()
        info['pts_table'] = [1024 + n * 512 for n in range(info['nb_frames'])]
        self.assertEqual(cj.frame_to_seconds(3, info), (1024 + 3 * 512) / 12288.0)

    def test_out_of_range_returns_none(self):
        info = _film_like_probe_info(nb=100)
        self.assertIsNone(cj.frame_to_seconds(100, info))

    def test_vfr_table_gives_exact_times(self):
        info = _film_like_probe_info()
        info['avg_fps'] = Fraction(30000, 1001)
        jittered = [n * 512 + (7 if n % 3 == 0 else 0) for n in range(info['nb_frames'])]
        info['pts_table'] = jittered
        for n in (0, 5, 99):
            self.assertEqual(cj.frame_to_seconds(n, info),
                             float(jittered[n] * info['time_base']))


class TestCfrUniformity(unittest.TestCase):
    def test_uniform_table_is_cfr(self):
        info = _film_like_probe_info()
        is_cfr, stride, frac = cj.cfr_uniformity(info)
        self.assertTrue(is_cfr)
        self.assertEqual(stride, 512)
        self.assertEqual(frac, 1.0)

    def test_jittered_table_flagged_not_cfr(self):
        info = _film_like_probe_info()
        info['pts_table'] = [n * 512 + (n % 2) for n in range(info['nb_frames'])]
        is_cfr, stride, frac = cj.cfr_uniformity(info)
        self.assertFalse(is_cfr)

    def test_verify_tiles_rejects_out_of_bounds(self):
        info = _film_like_probe_info(nb=300)
        tiles = [(0, 200, 200, 322)]  # 322 > 300
        with self.assertRaises(SystemExit):
            cj.verify_tiles(tiles, info)

    def test_verify_tiles_accepts_in_bounds(self):
        info = _film_like_probe_info(nb=300)
        cj.verify_tiles([(0, 100, 100, 222)], info)  # no raise


class TestTiling(unittest.TestCase):
    STEP = 122  # at 24 fps

    def test_one_frame_seam_between_adjacent_tiles(self):
        # cut [0, 244): tiles at 0 and 122.
        starts = cj.tile_cut(0, 244, self.STEP)
        self.assertEqual(starts, [0, 122])
        # content windows are inclusive of F+step, so neighbors share frame 122
        windows = [(F, F + self.STEP) for F in starts]
        self.assertEqual(windows[0][1], windows[1][0])

    def test_exact_multiple_emits_no_tail(self):
        self.assertEqual(cj.tile_cut(0, 366, self.STEP), [0, 122, 244])

    def test_end_aligned_tail(self):
        starts = cj.tile_cut(0, 300, self.STEP)
        self.assertEqual(starts, [0, 122, 178])  # tail = fe - step
        self.assertEqual(starts[-1] + self.STEP, 300)
        # tail overlaps the previous tile by step - remainder = 122 - 56 = 66
        overlap = (starts[-2] + self.STEP) - starts[-1]
        self.assertEqual(overlap, self.STEP - (300 - 244))

    def test_min_tail_frames_skips_small_remainder(self):
        # remainder is 56 for [0, 300); require at least 57 -> no tail
        self.assertEqual(cj.tile_cut(0, 300, self.STEP, min_tail_frames=57), [0, 122])
        self.assertEqual(cj.tile_cut(0, 300, self.STEP, min_tail_frames=56), [0, 122, 178])

    def test_cut_shorter_than_step_yields_no_tiles(self):
        self.assertEqual(cj.tile_cut(0, 121, self.STEP), [])

    def test_min_frames_drop(self):
        cuts = [(0, 300), (300, 350), (350, 472)]
        tiles, dropped = cj.build_tiles(cuts, self.STEP)
        self.assertEqual([d[3] for d in dropped], [50])       # only (300,350)
        self.assertEqual(len(tiles), 3 + 1)                   # [0,300): 3 tiles; (350,472): exactly 1
        # (350,472) has length 122 == step -> exactly one tile, no tail
        self.assertTrue(all(t[1] + self.STEP <= 472 for t in tiles if t[0] == 2))

    def test_min_frames_override_can_produce_untileable_kept_cut(self):
        # A cut >= min_frames but < step must still be reported as dropped,
        # never silently produce zero tiles.
        tiles, dropped = cj.build_tiles([(0, 110)], self.STEP, min_frames=100)
        self.assertEqual(tiles, [])
        self.assertEqual(len(dropped), 1)


class TestValidateCuts(unittest.TestCase):
    def test_clamps_past_eof_and_drops_empty(self):
        cuts, notes = cj.validate_cuts([[0, 10], [5, 5], [10, 999999999]], nb_frames=100)
        self.assertEqual(cuts, [(0, 10), (10, 100)])
        self.assertTrue(any('clamped' in n for n in notes))

    def test_gaps_between_cuts_are_preserved(self):
        # the pomegranates file has 2 real gaps; validation must not bridge them
        cuts, _ = cj.validate_cuts([[0, 100], [11112, 11256], [1200, 1400]], nb_frames=20000)
        self.assertEqual(cuts, [(0, 100), (1200, 1400), (11112, 11256)])
        # no tile may span a gap because tiling is always within one cut
        tiles, _ = cj.build_tiles(cuts, 122)
        for (idx, F, cs, ce) in tiles:
            fs, fe = cuts[idx]
            self.assertGreaterEqual(cs, fs)
            self.assertLessEqual(ce, fe)


class TestLinkFallback(unittest.TestCase):
    def _mk(self, tmp, side_effect):
        src = os.path.join(tmp, 'src.mp4')
        dst = os.path.join(tmp, 'dst.mp4')
        with open(src, 'wb') as f:
            f.write(b'dummy')
        return src, dst, side_effect

    def test_hardlink_path(self):
        with tempfile.TemporaryDirectory() as tmp:
            src, dst, _ = self._mk(tmp, None)
            kind = cj.link_source(src, dst)
            self.assertEqual(kind, 'link')
            self.assertEqual(os.stat(src).st_nlink, 2)

    def test_exdev_falls_back_to_clone(self):
        with tempfile.TemporaryDirectory() as tmp:
            src, dst, _ = self._mk(tmp, None)
            real_link = os.link
            def exdev(a, b, *args, **kw):
                raise OSError(errno.EXDEV, 'cross-device link not permitted')
            with patch('os.link', side_effect=exdev), \
                 patch('subprocess.run') as run:
                def fake_clone(cmd, **kw):
                    self.assertEqual(cmd, ['cp', '-c', src, dst])
                    with open(dst, 'wb') as f:
                        f.write(b'dummy')
                    return MagicMock(returncode=0)
                run.side_effect = fake_clone
                kind = cj.link_source(src, dst)
            self.assertEqual(kind, 'clone')

    def test_exdev_clone_failure_falls_back_to_copy(self):
        with tempfile.TemporaryDirectory() as tmp:
            src, dst, _ = self._mk(tmp, None)
            def exdev(a, b, *args, **kw):
                raise OSError(errno.EXDEV, 'cross-device link not permitted')
            with patch('os.link', side_effect=exdev), \
                 patch('subprocess.run', side_effect=FileNotFoundError('no cp -c')):
                kind = cj.link_source(src, dst)
            self.assertEqual(kind, 'copy')
            self.assertTrue(os.path.exists(dst))


class TestSidecarRoundTrip(unittest.TestCase):
    """Sidecars must load through data/dataset.py ImageConfig.from_dict exactly
    as Dataset.__sidecar_cfg feeds them (keys caption/start_time/end_time)."""

    def test_round_trip(self):
        from data.dataset import ImageConfig
        with tempfile.TemporaryDirectory() as tmp:
            sc = os.path.join(tmp, 'clip_0001_0000.json')
            start, end = 1499.0, 1505.0625
            cj.write_sidecar(sc, 'a woman walks through a market', start, end)
            with open(sc) as f:
                cfg = ImageConfig.from_dict(json.load(f))
            self.assertEqual(cfg.video_start_time, start)
            self.assertEqual(cfg.video_end_time, end)
            # main_prompts is a weight dict (safe_set/dict.fromkeys shape)
            self.assertIn('a woman walks through a market', cfg.main_prompts)


class TestDryRunDriver(unittest.TestCase):
    """main() end-to-end on synthetic cuts with probe mocked."""

    def test_dry_run_counts(self):
        cuts = [[0, 300], [300, 350], [350, 472]]  # 3 tiles + drop + 1 tile
        with tempfile.TemporaryDirectory() as tmp:
            src = os.path.join(tmp, 'film.mp4')
            open(src, 'wb').close()
            cuts_path = os.path.join(tmp, 'cuts.json')
            with open(cuts_path, 'w') as f:
                json.dump(cuts, f)
            outdir = os.path.join(tmp, 'out')
            info = _film_like_probe_info()
            with patch.object(cj, 'probe', return_value=info):
                # verification is pure (table-based), so exercise it here too
                stats = cj.main(['--source', src, '--cuts', cuts_path,
                                 '--outdir', outdir, '--dry-run'])
            self.assertEqual(stats['step'], 122)
            self.assertEqual(stats['valid_cuts'], 3)
            self.assertEqual(stats['dropped_cuts'], 1)
            self.assertEqual(stats['tiles'], 4)
            self.assertEqual(stats['written'], 4)
            self.assertEqual(os.listdir(outdir), [])  # dry run writes nothing

    def test_real_run_writes_sidecars_and_manifest(self):
        cuts = [[0, 244]]
        with tempfile.TemporaryDirectory() as tmp:
            src = os.path.join(tmp, 'film.mp4')
            with open(src, 'wb') as f:
                f.write(b'x')
            cuts_path = os.path.join(tmp, 'cuts.json')
            with open(cuts_path, 'w') as f:
                json.dump(cuts, f)
            outdir = os.path.join(tmp, 'out')
            info = _film_like_probe_info()
            with patch.object(cj, 'probe', return_value=info):
                stats = cj.main(['--source', src, '--cuts', cuts_path,
                                 '--outdir', outdir, '--no-verify'])
            self.assertEqual(stats['tiles'], 2)
            clip0 = os.path.join(outdir, 'film_0000_0000.mp4')
            clip1 = os.path.join(outdir, 'film_0000_0001.mp4')
            self.assertTrue(os.path.exists(clip0))
            self.assertEqual(os.stat(clip0).st_nlink, 3)  # src + 2 clips on same fs
            # sidecar stem matches clip stem
            sc_path = clip1.replace('.mp4', '.json')
            with open(sc_path) as f:
                sc = json.load(f)
            from data.dataset import ImageConfig
            cfg = ImageConfig.from_dict(sc)
            # tile 1 (F=122): start_time = pts[122] - 1.0, end_time = pts[244]
            self.assertEqual(cfg.video_start_time, 122 / 24.0 - 1.0)
            self.assertEqual(cfg.video_end_time, 244 / 24.0)
            # tile 0 (F=0): pts[-24] doesn't exist, so start_time floors at -1.0;
            # the trainer's last_possible clamp makes the window start at frame 0.
            with open(clip0.replace('.mp4', '.json')) as f:
                cfg0 = ImageConfig.from_dict(json.load(f))
            self.assertEqual(cfg0.video_start_time, -1.0)
            self.assertEqual(cfg0.video_end_time, 122 / 24.0)
            with open(os.path.join(outdir, 'tiles.jsonl')) as f:
                manifest = [json.loads(l) for l in f]
            self.assertEqual(len(manifest), 2)
            self.assertEqual(manifest[0]['content_frames'], [0, 122])
            self.assertEqual(manifest[1]['content_frames'], [122, 244])


if __name__ == '__main__':
    unittest.main()
