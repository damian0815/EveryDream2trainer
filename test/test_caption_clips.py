"""Unit tests for scripts/caption_clips.py (bd EveryDream2trainer-l87).

CPU only, no GPU, no network: frame grabbing and HTTP are mocked. The real
end-to-end acceptance run is separate (see issue notes).
"""
import io
import json
import os
import pathlib
import sys
import tempfile
import unittest
from unittest.mock import MagicMock, patch

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent / 'scripts'))
import caption_clips as cc  # noqa: E402


def _rec(start=77 / 24.0 - 1.0, end=199 / 24.0):
    return {'clip': '/data/tile_0001_0000.mp4', 'sidecar': '/data/tile_0001_0000.json',
            'cut_index': 1, 'content_frames': [77, 199], 'start_time': start, 'end_time': end}


class TestSampleTimes(unittest.TestCase):
    def test_targets_are_pct_of_content_window_not_sidecar_times(self):
        rec = _rec()
        cs, ce = rec['start_time'] + 1.0, rec['end_time']
        t0, t1, t2 = cc.sample_times(rec)
        self.assertAlmostEqual(t0, cs + 0.15 * (ce - cs))
        self.assertAlmostEqual(t1, cs + 0.50 * (ce - cs))
        self.assertAlmostEqual(t2, cs + 0.85 * (ce - cs))

    def test_all_targets_inside_content_window(self):
        # the issue's correctness bar: frames must be within [F, F+step]
        rec = _rec()
        for t in cc.sample_times(rec):
            self.assertGreaterEqual(t, rec['start_time'] + 1.0)
            self.assertLess(t, rec['end_time'])

    def test_pre_roll_is_ignored_for_sampling(self):
        # sampling from start_time (which sits 1 s early) would caption the
        # previous tile; verify the first target is NOT start_time+pct*(dur)
        rec = _rec()
        naive = rec['start_time'] + 0.15 * (rec['end_time'] - rec['start_time'])
        self.assertGreater(cc.sample_times(rec)[0], naive)


class TestCleanCaption(unittest.TestCase):
    TEN = ' '.join(f'Sentence number {i}.' for i in range(1, 11))

    def test_strips_quotes_and_collapses_newlines(self):
        raw = '\n\n  "A still.\nIt holds.  "\n\n'
        text, warns = cc.clean_caption(raw)
        self.assertEqual(text, 'A still. It holds.')

    def test_motion_score_echo_stripped_case_insensitive(self):
        text, warns = cc.clean_caption(self.TEN + ' Motion Score: 42.')
        self.assertNotIn('motion score', text.lower())
        self.assertTrue(any('motion score' in w for w in warns))

    def test_no_motion_phrase_passes_through(self):
        text, warns = cc.clean_caption(self.TEN)
        self.assertEqual(text, self.TEN)
        self.assertEqual(warns, [])

    def test_sentence_count_warns_but_keeps_text(self):
        text, warns = cc.clean_caption('One. Two. Three.')
        self.assertEqual(text, 'One. Two. Three.')
        self.assertTrue(any('sentence count 3' in w for w in warns))

    def test_truncates_at_sentence_boundary(self):
        text, warns = cc.clean_caption(self.TEN, max_len=40)
        self.assertLessEqual(len(text), 40)
        self.assertTrue(text.endswith('.'))
        self.assertTrue(any('truncated' in w for w in warns))
        # truncation lands on whole sentences only
        sents = cc.split_sentences(self.TEN)
        self.assertTrue(any(text == ' '.join(sents[:n]) for n in range(1, len(sents) + 1)))

    def test_ten_sentences_ok(self):
        _, warns = cc.clean_caption(self.TEN)
        self.assertFalse(any('sentence count' in w for w in warns))


class TestSidecarHandling(unittest.TestCase):
    def _sidecar(self, tmp, caption):
        p = os.path.join(tmp, 't.json')
        with open(p, 'w') as f:
            json.dump({'caption': caption, 'start_time': 1.0, 'end_time': 6.0}, f)
        return p

    def test_needs_caption_placeholder_and_empty(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.assertFalse(cc.needs_caption(self._sidecar(tmp, 'a real caption'), 'a film still', False))
            self.assertTrue(cc.needs_caption(self._sidecar(tmp, 'a film still'), 'a film still', False))
            self.assertTrue(cc.needs_caption(self._sidecar(tmp, ''), 'a film still', False))
            self.assertTrue(cc.needs_caption(self._sidecar(tmp, 'a real caption'), 'a film still', True))
            self.assertTrue(cc.needs_caption(os.path.join(tmp, 'nope.json'), 'a film still', False))

    def test_write_caption_preserves_other_keys(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = self._sidecar(tmp, 'a film still')
            cc.write_caption(p, 'a queen sits beneath a canopy')
            with open(p) as f:
                data = json.load(f)
            self.assertEqual(data['caption'], 'a queen sits beneath a canopy')
            self.assertEqual(data['start_time'], 1.0)   # ImageConfig.from_dict contract
            self.assertEqual(data['end_time'], 6.0)

    def test_write_caption_is_atomic_no_tmp_litter(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = self._sidecar(tmp, 'a film still')
            cc.write_caption(p, 'done')
            self.assertEqual(os.listdir(tmp), ['t.json'])


class TestEndpoint(unittest.TestCase):
    def test_auto_picks_first_model(self):
        resp = MagicMock()
        resp.json.return_value = {'data': [{'id': 'gemma-vision'}, {'id': 'other'}]}
        resp.raise_for_status.return_value = None
        with patch.object(cc.requests, 'get', return_value=resp):
            ok, model = cc.probe_model('http://x', 1.0)
        self.assertTrue(ok)
        self.assertEqual(model, 'gemma-vision')

    def test_unreachable_reports_clearly(self):
        with patch.object(cc.requests, 'get', side_effect=cc.requests.exceptions.ConnectionError()):
            ok, reason = cc.probe_model('http://x', 1.0)
        self.assertFalse(ok)
        self.assertIn('cannot reach http://x', reason)

    def test_retries_on_5xx_then_succeeds(self):
        ok_resp = MagicMock()
        ok_resp.status_code = 200
        ok_resp.raise_for_status.return_value = None
        ok_resp.json.return_value = {'choices': [{'message': {'content': 'text'}}]}
        bad = MagicMock()
        bad.status_code = 503
        with patch.object(cc.requests, 'post', side_effect=[bad, bad, ok_resp]) as post, \
             patch.object(cc.time, 'sleep'):
            out = cc.request_caption('http://x', '', {}, timeout=1, retries=2)
        self.assertEqual(out, 'text')
        self.assertEqual(post.call_count, 3)

    def test_gives_up_after_retries(self):
        bad = MagicMock()
        bad.status_code = 500
        with patch.object(cc.requests, 'post', return_value=bad), patch.object(cc.time, 'sleep'):
            with self.assertRaises(RuntimeError):
                cc.request_caption('http://x', '', {}, timeout=1, retries=2)


class TestPayload(unittest.TestCase):
    def test_payload_shape_and_order(self):
        payload = cc.build_payload('m', 'PROMPT', ['YUU1', 'SUQy', 'SUQz'], 0.4)
        content = payload['messages'][0]['content']
        self.assertEqual(content[0], {'type': 'text', 'text': 'PROMPT'})
        urls = [c['image_url']['url'] for c in content[1:]]
        self.assertEqual(urls, ['data:image/jpeg;base64,YUU1',
                                'data:image/jpeg;base64,SUQy',
                                'data:image/jpeg;base64,SUQz'])  # chronological

    def test_frame_to_jpeg_b64_downscales_large_frames(self):
        big = np.zeros((2048, 4096, 3), dtype=np.uint8)
        b64 = cc.frame_to_jpeg_b64(big)
        import base64 as b64mod
        from PIL import Image
        img = Image.open(io.BytesIO(b64mod.b64decode(b64)))
        self.assertLessEqual(max(img.size), cc.JPEG_MAX_EDGE)
        self.assertGreater(len(b64), 0)


class TestCaptionTileFlow(unittest.TestCase):
    def _args(self, tmp, rec, **over):
        ns = cc.build_argparser().parse_args(['--clips-dir', tmp] + [
            a for k, v in over.items() for a in (f'--{k.replace("_", "-")}', str(v))])
        return ns

    def test_skip_filled_unless_force(self):
        with tempfile.TemporaryDirectory() as tmp:
            rec = _rec()
            rec['sidecar'] = os.path.join(tmp, 't.json')
            with open(rec['sidecar'], 'w') as f:
                json.dump({'caption': 'already described', 'start_time': 1.0, 'end_time': 6.0}, f)
            args = self._args(tmp, rec)
            res = cc.caption_tile(rec, args, 'm')
            self.assertEqual(res['status'], 'skipped')
            args.force = True
            with patch.object(cc, 'grab_frames', return_value=[np.zeros((8, 8, 3), np.uint8)] * 3), \
                 patch.object(cc, 'request_caption', return_value=TestCleanCaption.TEN):
                res = cc.caption_tile(rec, args, 'm')
            self.assertEqual(res['status'], 'filled')

    def test_filled_writes_hygienic_caption(self):
        with tempfile.TemporaryDirectory() as tmp:
            rec = _rec()
            rec['sidecar'] = os.path.join(tmp, 't.json')
            with open(rec['sidecar'], 'w') as f:
                json.dump({'caption': 'a film still', 'start_time': 1.0, 'end_time': 6.0}, f)
            args = self._args(tmp, rec)
            raw = '"' + TestCleanCaption.TEN + '\nmotion score: 77."'
            with patch.object(cc, 'grab_frames', return_value=[np.zeros((8, 8, 3), np.uint8)] * 3), \
                 patch.object(cc, 'request_caption', return_value=raw):
                res = cc.caption_tile(rec, args, 'm')
            with open(rec['sidecar']) as f:
                data = json.load(f)
            self.assertEqual(res['status'], 'filled')
            self.assertNotIn('motion score', data['caption'])
            self.assertFalse(data['caption'].startswith('"'))
            self.assertNotIn('\n', data['caption'])
            self.assertEqual(data['start_time'], 1.0)

    def test_main_exit_nonzero_when_a_tile_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            rec = _rec()
            rec['clip'] = os.path.join(tmp, 't.mp4')
            rec['sidecar'] = os.path.join(tmp, 't.json')
            with open(rec['sidecar'], 'w') as f:
                json.dump({'caption': 'a film still', 'start_time': 1.0, 'end_time': 6.0}, f)
            with open(os.path.join(tmp, 'tiles.jsonl'), 'w') as f:
                f.write(json.dumps(rec) + '\n')
            with patch.object(cc, 'probe_model', return_value=(True, 'm')), \
                 patch.object(cc, 'grab_frames', side_effect=RuntimeError('decode boom')):
                rc = cc.main(['--clips-dir', tmp, '--retries', '0'])
            self.assertEqual(rc, 1)


class TestRewriteMode(unittest.TestCase):
    """bd EveryDream2trainer-90c: text-only copy-edit pass stripping frame-talk."""

    LEAKY = ('Here is a description of the three frames: All three frames show a woman '
             'seated beneath a canopy. In the first frame she holds a cloth. They are nearly '
             'identical. The light is warm.')
    CLEAN = ('A woman is seated beneath a canopy. She holds a cloth in her lap. '
             'The light is warm. The scene is still. The canopy is patterned. '
             'Her posture is upright. The cloth is pale. A shadow falls behind her. '
             'The wall is stone. The moment feels held.')

    def _args(self, tmp, **over):
        base = ['--clips-dir', tmp, '--rewrite']
        for k, v in over.items():
            base += [f'--{k.replace("_", "-")}', str(v)]
        return cc.build_argparser().parse_args(base)

    def _sidecar(self, tmp, caption='leaky caption text'):
        p = os.path.join(tmp, 't.json')
        with open(p, 'w') as f:
            json.dump({'caption': caption, 'start_time': 1.0, 'end_time': 6.0}, f)
        return p

    def test_rewrite_payload_is_text_only_and_interpolates(self):
        args = cc.build_argparser().parse_args(
            ['--clips-dir', '/x', '--rewrite', '--dry-run'])
        payload = cc.build_rewrite_payload('m', args.rewrite_prompt, self.LEAKY, 0.4)
        content = payload['messages'][0]['content']
        self.assertIsInstance(content, str)
        self.assertIn('three sampled still frames', content)
        self.assertIn(self.LEAKY[:40], content)

    def test_rewrites_and_stashes_original(self):
        with tempfile.TemporaryDirectory() as tmp:
            rec = {'clip': os.path.join(tmp, 't.mp4'), 'sidecar': self._sidecar(tmp, self.LEAKY)}
            args = self._args(tmp)
            with patch.object(cc, 'request_caption', return_value='" ' + self.CLEAN + ' "'):
                res = cc.rewrite_tile(rec, args, 'm')
            self.assertEqual(res['status'], 'rewritten')
            data = json.load(open(rec['sidecar']))
            self.assertEqual(data['caption'], self.CLEAN)      # quotes stripped by hygiene
            self.assertEqual(data['caption_original'], self.LEAKY)
            self.assertEqual(data['start_time'], 1.0)
            self.assertEqual(data['end_time'], 6.0)

    def test_resume_skips_already_rewritten(self):
        with tempfile.TemporaryDirectory() as tmp:
            rec = {'clip': 't.mp4', 'sidecar': self._sidecar(tmp, self.LEAKY)}
            args = self._args(tmp)
            with patch.object(cc, 'request_caption', return_value=self.CLEAN):
                cc.rewrite_tile(rec, args, 'm')
            res = cc.rewrite_tile(rec, args, 'm')  # no force -> skip
            self.assertEqual(res['status'], 'skipped')
            args.force = True
            with patch.object(cc, 'request_caption', return_value=self.CLEAN + ' Extra.'):
                cc.rewrite_tile(rec, args, 'm')
            data = json.load(open(rec['sidecar']))
            # force re-run must not clobber the original stash
            self.assertEqual(data['caption_original'], self.LEAKY)

    def test_placeholder_caption_is_a_failure_not_a_rewrite(self):
        with tempfile.TemporaryDirectory() as tmp:
            rec = {'clip': 't.mp4', 'sidecar': self._sidecar(tmp, 'a film still')}
            with self.assertRaises(RuntimeError):
                cc.rewrite_tile(rec, self._args(tmp), 'm')

    def test_residual_leaks_are_flagged(self):
        with tempfile.TemporaryDirectory() as tmp:
            rec = {'clip': 't.mp4', 'sidecar': self._sidecar(tmp, self.LEAKY)}
            with patch.object(cc, 'request_caption',
                              return_value='All three frames show a woman. She sits.'):
                res = cc.rewrite_tile(rec, self._args(tmp), 'm')
            self.assertIn('three_frames', res['leaks'])
            self.assertTrue(any('residual frame-talk' in w for w in res['warnings']))

    def test_leak_phrases_detect_known_patterns(self):
        self.assertEqual(
            cc.leak_phrases('Here is a description: all three frames agree. In the first frame, a horse.'),
            ['meta_intro', 'three_frames', 'frame_ordinal'])
        self.assertEqual(cc.leak_phrases('A horse stands in a courtyard.'), [])

    def test_hybrid_classification_selects_prompts(self):
        # class A draft (comparison is load-bearing) -> merge prompt with example
        a_args = cc.build_argparser().parse_args(['--clips-dir', '/x', '--rewrite', '--dry-run'])
        with tempfile.TemporaryDirectory() as tmp:
            rec_a = {'clip': 'a.mp4', 'sidecar': self._sidecar(tmp, self.LEAKY)}
            res = cc.rewrite_tile(rec_a, a_args, 'm')
            self.assertEqual(res['class'], 'A')
            self.assertIn('Never write these phrases', res['payload']['messages'][0]['content'])
            self.assertIn('A rider on a white horse', res['payload']['messages'][0]['content'])

    def test_hybrid_class_b_uses_copy_edit(self):
        # incidental mention only: "the image" without cross-frame comparison -> class B
        b_draft = ('A woman kneels by a stream, pouring water from a clay jug. '
                   'The image quality is soft and diffused. Cool green light fills the scene.')
        b_args = cc.build_argparser().parse_args(['--clips-dir', '/x', '--rewrite', '--dry-run'])
        with tempfile.TemporaryDirectory() as tmp:
            rec_b = {'clip': 'b.mp4', 'sidecar': self._sidecar(tmp, b_draft)}
            res = cc.rewrite_tile(rec_b, b_args, 'm')
            self.assertEqual(res['class'], 'B')
            self.assertIn('You are editing a caption', res['payload']['messages'][0]['content'])

    def test_classify_caption_boundaries(self):
        self.assertEqual(cc.classify_caption('All three frames show the same room.'), 'A')
        self.assertEqual(cc.classify_caption('In the first frame, a horse.'), 'A')
        self.assertEqual(cc.classify_caption('Slight variations between the frames.'), 'A')
        self.assertEqual(cc.classify_caption('A horse stands in a sunlit yard.'), 'B')

    def test_main_rewrite_dispatch_and_exit_zero(self):
        with tempfile.TemporaryDirectory() as tmp:
            clip = os.path.join(tmp, 't.mp4')
            sidecar = self._sidecar(tmp, self.LEAKY)   # tmp/t.json
            rec = {'clip': clip, 'sidecar': sidecar,
                   'start_time': 1.0, 'end_time': 6.0, 'content_frames': [0, 122]}
            with open(os.path.join(tmp, 'tiles.jsonl'), 'w') as f:
                f.write(json.dumps(rec) + '\n')
            with patch.object(cc, 'probe_model', return_value=(True, 'm')), \
                 patch.object(cc, 'request_caption', return_value=self.CLEAN):
                rc = cc.main(['--clips-dir', tmp, '--rewrite'])
            self.assertEqual(rc, 0)
            data = json.load(open(sidecar))
            self.assertEqual(data['caption'], self.CLEAN)
            self.assertEqual(data['caption_original'], self.LEAKY)


if __name__ == '__main__':
    unittest.main()
