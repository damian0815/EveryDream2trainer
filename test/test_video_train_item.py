import sys
import unittest
import os
import pathlib
import random
import tempfile
from fractions import Fraction
from unittest.mock import MagicMock

import numpy as np

DATA_PATH = pathlib.Path('./test/data')


def _touch_file(path):
    with open(path, 'wb') as f:
        f.write(b'')


def _seed_module_mocks():
    """Make `import av`/`import cv2` at data.video_train_item's top level
    work on machines where the real libs are absent. Returns seeded names
    for cleanup. (Callers must still patch the module *attributes*: once
    video_train_item has been imported against the real libs, sys.modules
    swaps have no effect on it.)"""
    seeded = []
    for mod_name in ('av', 'cv2'):
        if mod_name not in sys.modules:
            sys.modules[mod_name] = MagicMock()
            seeded.append(mod_name)
    return seeded


def _unseed_module_mocks(seeded):
    for mod_name in seeded:
        if mod_name in sys.modules and isinstance(sys.modules[mod_name], MagicMock):
            del sys.modules[mod_name]


def _make_mock_container(path, **kwargs):
    """Return a mock av container that yields frames sized per-path."""
    path = str(path)
    if 'big' in path:
        w, h, n_frames = 128, 128, 8
    else:
        w, h, n_frames = 64, 64, 16

    container = MagicMock()
    stream = MagicMock()
    stream.average_rate = Fraction(30, 1)
    stream.time_base = Fraction(1, 30)
    container.streams.video = [stream]

    frame_data = np.random.randint(0, 256, (n_frames, h, w, 3), dtype=np.uint8)
    frames = []
    for i in range(n_frames):
        f = MagicMock()
        f.pts = i
        f.to_ndarray.return_value = frame_data[i]
        f.height = h
        f.width = w
        frames.append(f)

    packet = MagicMock()
    packet.decode.return_value = frames
    container.demux.return_value = [packet]

    return container


class TestVideoTrainItem(unittest.TestCase):

    def setUp(self):
        self.test_dir = tempfile.mkdtemp()
        self.video_path = os.path.join(self.test_dir, "test_video.mp4")
        _touch_file(self.video_path)
        self._seeded = _seed_module_mocks()
        import data.video_train_item as vti
        # Always patch the attributes, never sys.modules: these fixtures are
        # 0-byte files that the *real* av cannot decode, so the mocks must be
        # in place even when the real libs (or a prior test's real imports)
        # win the sys.modules race.
        self._orig_libs = (vti.av, vti.cv2)
        vti.av = MagicMock()
        vti.cv2 = MagicMock()
        vti.cv2.resize.side_effect = (
            lambda img, dsize, **kw: np.zeros((dsize[1], dsize[0], 3), dtype=np.uint8)
        )
        vti.av.open.side_effect = _make_mock_container

    def tearDown(self):
        import shutil
        import data.video_train_item as vti
        vti.av, vti.cv2 = self._orig_libs
        shutil.rmtree(self.test_dir, ignore_errors=True)
        _unseed_module_mocks(self._seeded)

    def test_hydrate_shape(self):
        from data.video_train_item import VideoTrainItem
        from data.image_train_item import ImageCaption

        caption = ImageCaption("a test video", 1.0, [], [], 2048, False)
        item = VideoTrainItem(
            pathname=self.video_path,
            caption=caption,
            target_wh=(64, 64),
            video_frames=8,
        )
        item.hydrate()
        frames = item.frames
        self.assertEqual(frames.ndim, 4)
        self.assertEqual(frames.shape[0], 8)
        self.assertEqual(frames.shape[1], 64)
        self.assertEqual(frames.shape[2], 64)
        self.assertEqual(frames.shape[3], 3)

    def test_hydrate_pixel_range(self):
        from data.video_train_item import VideoTrainItem
        from data.image_train_item import ImageCaption

        caption = ImageCaption("a test video", 1.0, [], [], 2048, False)
        item = VideoTrainItem(
            pathname=self.video_path,
            caption=caption,
            target_wh=(64, 64),
            video_frames=8,
        )
        item.hydrate()
        frames = item.frames
        self.assertGreaterEqual(frames.min(), 0)
        self.assertLessEqual(frames.max(), 255)

    def test_is_video_property(self):
        from data.video_train_item import VideoTrainItem
        from data.image_train_item import ImageCaption

        caption = ImageCaption("a test video", 1.0, [], [], 2048, False)
        item = VideoTrainItem(
            pathname=self.video_path,
            caption=caption,
            target_wh=(64, 64),
            video_frames=8,
        )
        self.assertTrue(item.is_video)

    def test_hydrate_crop_jitter_noop_when_small(self):
        """When source == target resolution, crop jitter should be a no-op."""
        from data.video_train_item import VideoTrainItem
        from data.image_train_item import ImageCaption

        caption = ImageCaption("test", 1.0, [], [], 2048, False)
        item = VideoTrainItem(
            pathname=self.video_path,
            caption=caption,
            target_wh=(64, 64),
            video_frames=8,
        )
        result, crop_info = item.hydrate(crop_jitter=0.5, return_crop_info=True)
        self.assertEqual(crop_info, (0, 0, 64, 64))
        self.assertEqual(result.frames.shape, (8, 64, 64, 3))

    def test_hydrate_crop_jitter_larger_source(self):
        """When source > target and crop_jitter > 0, crop should reduce area."""
        from data.video_train_item import VideoTrainItem
        from data.image_train_item import ImageCaption

        big_path = os.path.join(self.test_dir, "big_video.mp4")
        _touch_file(big_path)

        caption = ImageCaption("test", 1.0, [], [], 2048, False)
        item = VideoTrainItem(
            pathname=big_path,
            caption=caption,
            target_wh=(64, 64),
            video_frames=8,
        )
        # Seed the rng: with crop_jitter=1.0 an unseeded draw can make
        # left+right (or top+bottom) exceed the 128px source and produce an
        # empty crop — the test must be deterministic (see TestDpo tests).
        result, crop_info = item.hydrate(crop_jitter=1.0, return_crop_info=True,
                                         rng=random.Random(42))
        crop_x, crop_y, uncropped_w, uncropped_h = crop_info
        # source was 128x128, so uncropped should reflect that
        self.assertEqual(uncropped_w, 128)
        self.assertEqual(uncropped_h, 128)
        # crop_topleft should be non-zero because we had spare pixels
        self.assertGreater(crop_x + crop_y, 0)
        # final frames should be 64x64
        self.assertEqual(result.frames.shape, (8, 64, 64, 3))


class TestOfficialFrameParityMode(unittest.TestCase):
    """Bead 2up.3 harness parity: mode 'official' replaces ED frame selection +
    resize with the official decode (first N consecutive frames from 0) and
    float bilinear resize_crop_to_fill. Ground truth:
    debug/sana_ref/video_dataset_frames.py."""

    def setUp(self):
        self.test_dir = tempfile.mkdtemp()
        self.video_path = os.path.join(self.test_dir, "test_video.mp4")
        _touch_file(self.video_path)
        self._seeded = _seed_module_mocks()
        import data.video_train_item as vti
        self._orig_libs = (vti.av, vti.cv2)
        vti.av = MagicMock()
        vti.cv2 = MagicMock()
        self._vti = vti
        vti.set_harness_frames_mode("ed")

    def tearDown(self):
        import shutil
        self._vti.set_harness_frames_mode("ed")
        self._vti.av, self._vti.cv2 = self._orig_libs
        shutil.rmtree(self.test_dir, ignore_errors=True)
        _unseed_module_mocks(self._seeded)

    def _make_const_container(self, w, h, n_frames, value=128):
        container = MagicMock()
        stream = MagicMock()
        stream.average_rate = Fraction(16, 1)
        stream.time_base = Fraction(1, 16)
        container.streams.video = [stream]
        frames = []
        for _ in range(n_frames):
            f = MagicMock()
            f.to_ndarray.return_value = np.full((h, w, 3), value, dtype=np.uint8)
            frames.append(f)
        # official-parity decode path: container.decode(stream)
        container.decode.return_value = frames
        return container

    def _item(self, target_wh, video_frames=8):
        from data.video_train_item import VideoTrainItem
        return VideoTrainItem(pathname=self.video_path, caption="test",
                              target_wh=target_wh, video_frames=video_frames)

    def test_mode_validation(self):
        with self.assertRaises(ValueError):
            self._vti.set_harness_frames_mode("bogus")
        self._vti.set_harness_frames_mode("official")
        self.assertEqual(self._vti.get_harness_frames_mode(), "official")

    def test_official_mode_first_n_consecutive_frames(self):
        self._vti.av.open.side_effect = lambda *a, **k: self._make_const_container(64, 64, 16)
        self._vti.set_harness_frames_mode("official")
        item = self._item(target_wh=(64, 64), video_frames=8)
        item.hydrate()
        # first 8 frames, float32 ALREADY normalized [-1,1]:
        # (128/255 - 0.5) / 0.5 = 0.0039216
        self.assertEqual(item.frames.shape, (8, 64, 64, 3))
        self.assertEqual(item.frames.dtype, np.float32)
        np.testing.assert_allclose(item.frames, (128 / 255 - 0.5) / 0.5, atol=1e-5)
        # decode path must NOT use the demux/pts machinery
        self._vti.av.open.assert_called_once_with(self.video_path)

    def test_official_mode_fill_crop_center(self):
        """64x64 -> target (w=32,h=64): larger ratio h/64=1 vs w/32=0.5 →
        resize to (64,64), crop columns centered at j=round((64-32)/2)=16."""
        self._vti.av.open.side_effect = lambda *a, **k: self._make_const_container(64, 64, 16)
        self._vti.set_harness_frames_mode("official")
        item = self._item(target_wh=(32, 64), video_frames=4)
        _, crop_info = item.hydrate(return_crop_info=True)
        self.assertEqual(item.frames.shape, (4, 64, 32, 3))
        self.assertEqual(crop_info, (0, 0, 64, 64))  # official crop is not "jitter"

    def test_official_resize_crop_to_fill_shapes(self):
        import torch
        from data.video_train_item import official_resize_crop_to_fill
        clip = torch.zeros(2, 3, 10, 10)  # (T,C,H,W)
        out = official_resize_crop_to_fill(clip, 4, 8)
        # rh=0.4 < rw=0.8 → else-branch: sh=round(10*0.8)=8, sw=8, i=2, j=0
        self.assertEqual(tuple(out.shape), (2, 3, 4, 8))
        out = official_resize_crop_to_fill(torch.zeros(2, 3, 8, 12), 4, 6)
        # rh=0.5, rw=0.5 → not rh>rw → sh=4, sw=6, i=j=0
        self.assertEqual(tuple(out.shape), (2, 3, 4, 6))

    def test_official_short_video_raises(self):
        self._vti.av.open.side_effect = lambda *a, **k: self._make_const_container(64, 64, 3)
        self._vti.set_harness_frames_mode("official")
        item = self._item(target_wh=(64, 64), video_frames=8)
        with self.assertRaises(ValueError):
            item.hydrate()


class TestSeekOnLoadFrames(unittest.TestCase):
    """Patch for bd EveryDream2trainer-0l6: _load_frames must container.seek
    to start_time instead of decoding from frame 0, clamp decode_deadline to
    end_time, and fall back to the from-start decode if seeking raises."""

    def _make_lazy_container(self, first_frame_idx, frame_count,
                             avg_fps, time_base_denom):
        """Mock container whose demux yields one frame per packet, lazily:
        frame.to_ndarray records which frames were actually decoded."""
        ticks_per_frame = time_base_denom // avg_fps
        container = MagicMock()
        stream = MagicMock()
        stream.average_rate = Fraction(avg_fps, 1)
        stream.time_base = Fraction(1, time_base_denom)
        container.streams.video = [stream]

        decoded_pts = []

        def make_packet(i):
            frame = MagicMock()
            frame.pts = i * ticks_per_frame

            def to_ndarray(format=None, _i=i):
                decoded_pts.append(_i * ticks_per_frame)
                return np.full((64, 64, 3), _i % 256, dtype=np.uint8)

            frame.to_ndarray.side_effect = to_ndarray
            packet = MagicMock()
            packet.decode.return_value = [frame]
            return packet

        container.demux.return_value = iter(
            make_packet(first_frame_idx + k) for k in range(frame_count))
        return container, stream, decoded_pts

    def _make_item(self, container, start_time=None, end_time=None,
                   avg_fps=24, time_base_denom=12288):
        import data.video_train_item as vti
        vti.av.open.return_value = container
        from data.video_train_item import VideoTrainItem
        return VideoTrainItem(
            pathname=self.video_path,
            caption='test',
            target_wh=(64, 64),
            video_frames=81,
            video_model_native_fps=16.0,
            start_time=start_time,
            end_time=end_time,
        )

    def setUp(self):
        self.test_dir = tempfile.mkdtemp()
        self.video_path = os.path.join(self.test_dir, "test_video.mp4")
        _touch_file(self.video_path)
        self._seeded = _seed_module_mocks()
        import data.video_train_item as vti
        self._orig_libs = (vti.av, vti.cv2)
        vti.av = MagicMock()
        vti.cv2 = MagicMock()
        vti.cv2.resize.side_effect = (
            lambda img, dsize, **kw: np.zeros((dsize[1], dsize[0], 3), dtype=np.uint8)
        )

    def tearDown(self):
        import shutil
        import data.video_train_item as vti
        vti.av, vti.cv2 = self._orig_libs
        shutil.rmtree(self.test_dir, ignore_errors=True)
        _unseed_module_mocks(self._seeded)

    # 24 fps / 12288 time_base: exactly 512 ticks per frame, like the real
    # pomegranates film (bd EveryDream2trainer-0l6).

    def test_seek_called_with_floor_of_start_time_over_time_base(self):
        # start_time 1500.0 -> frame 36000 -> pts 18432000.
        # Container serves frames from just before the target, like a real
        # backward keyframe seek would.
        container, stream, _ = self._make_lazy_container(35900, 200, 24, 12288)
        item = self._make_item(container, start_time=1500.0)
        item._load_frames(random.Random(0))
        container.seek.assert_called_once_with(1500.0 * 12288, stream=stream)
        stream.codec_context.flush_buffers.assert_called_once()

    def test_no_seek_when_start_time_missing_or_zero(self):
        for start_time in (None, 0.0):
            with self.subTest(start_time=start_time):
                container, _, _ = self._make_lazy_container(0, 200, 24, 12288)
                item = self._make_item(container, start_time=start_time)
                item._load_frames(random.Random(0))
                container.seek.assert_not_called()

    def test_seek_failure_falls_back_to_decode_from_start(self):
        container, _, _ = self._make_lazy_container(35900, 200, 24, 12288)
        container.seek.side_effect = ValueError('unseekable stream')
        item = self._make_item(container, start_time=1500.0)
        # Same served frames => same output as the seek-success path.
        frames = item._load_frames(random.Random(0))
        self.assertEqual(frames.shape[0], 81)

    def test_seek_does_not_change_output_frames(self):
        """With pre-start frames served (keyframe-then-discard pattern that
        line 161's pts filter already implements), seek and no-seek must yield
        byte-identical results."""
        first, count = 35900, 200
        c1, s1, _ = self._make_lazy_container(first, count, 24, 12288)
        with_seek = self._make_item(c1, start_time=1500.0)._load_frames(random.Random(0))
        c2, s2, _ = self._make_lazy_container(first, count, 24, 12288)
        # Disable the seek path by making it a no-op: identical served data,
        # output must match.
        c2.seek.side_effect = ValueError('simulated no-seek')
        no_seek = self._make_item(c2, start_time=1500.0)._load_frames(random.Random(0))
        self.assertTrue(np.array_equal(with_seek, no_seek))

    def test_decode_deadline_clamped_to_end_time(self):
        # start_time 0.5s, end_time 1.5s, 24fps: without the clamp the loop
        # would run to 0.5 + 2*5.0625 = 10.625s (frame 255); with it, only
        # through end_time + 1/fps (frame 37).
        container, _, decoded_pts = self._make_lazy_container(0, 500, 24, 12288)
        item = self._make_item(container, start_time=0.5, end_time=1.5)
        item._load_frames(random.Random(0))
        max_pts = max(decoded_pts)
        self.assertLess(max_pts, (0.5 + 2 * 81 / 16.0) * 12288)  # old deadline
        self.assertLessEqual(max_pts, (1.5 + 1 / 24.0) * 12288 + 512)  # end_time + ~1 frame

    def test_decode_deadline_unchanged_without_end_time(self):
        container, _, decoded_pts = self._make_lazy_container(0, 500, 24, 12288)
        item = self._make_item(container, start_time=0.5)
        item._load_frames(random.Random(0))
        # Old behavior: decodes past end of the 5s window toward the 2x deadline.
        self.assertGreater(max(decoded_pts), 6.0 * 12288)


class TestInjectMotionScore(unittest.TestCase):

    def test_inject_motion_score(self):
        from data.every_dream import _inject_motion_score
        result = _inject_motion_score("A cat baking a cake.", 30)
        self.assertEqual(result, "A cat baking a cake. motion score: 30.")

    def test_inject_motion_score_empty(self):
        from data.every_dream import _inject_motion_score
        result = _inject_motion_score("", 15)
        self.assertEqual(result, " motion score: 15.")

    def test_inject_motion_score_zero(self):
        from data.every_dream import _inject_motion_score
        result = _inject_motion_score("a video.", 0)
        self.assertEqual(result, "a video. motion score: 0.")


if __name__ == "__main__":
    unittest.main()
