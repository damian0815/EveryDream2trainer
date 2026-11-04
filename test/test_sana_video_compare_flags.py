"""Unit tests for the SANA video comparison-harness flags (bead 2up.2) and the
s78 fix that shipped three of them as sana VIDEO defaults (bead g12 root cause).

Covers: --sana_video_latent_norm, --sana_flow_shift, --sana_video_vae_dtype,
--sana_latent_sample, --sana_fixed_timesteps, --sana_dump_dir, the is_video default
gate, and the two shipped-JSON repairs (train_sana_video.json optimizer path,
sample_prompts_sanavideo.json validity). No GPU required.

Official semantics: debug/sana_ref/ (NVlabs/Sana @890e5000) and
doc/SANA_VIDEO_DEBUG.md (resolution in §7).
"""
import json
import os
import tempfile
import types
import unittest

import numpy as np
import torch

from core.flow_match_model import TrainFlowMatchEulerDiscreteScheduler

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
VIDEO_MODEL_ID = "Efficient-Large-Model/SANA-Video_2B_480p_diffusers"


class _FakeDist:
    """Stand-in for diffusers' DiagonalGaussianDistribution output (no .latent attr)."""

    def __init__(self, base):
        self._base = base

    def sample(self):
        return self._base.clone() + 100.0  # distinct from mode()

    def mode(self):
        return self._base.clone()


class _FakeKLOutput:
    def __init__(self, base):
        self.latent_dist = _FakeDist(base)


class _FakeDCOutput:
    def __init__(self, latents):
        self.latent = latents


class _FakeVAE:
    def __init__(self, out, config):
        self._out = out
        self.config = config

    def parameters(self):
        return iter([torch.zeros(1, dtype=torch.float32)])

    def encode(self, x):
        return self._out


def _fake_model(is_video, vae_config, out):
    return types.SimpleNamespace(is_video=is_video, dtype=torch.float32, vae=_FakeVAE(out, vae_config))


def _parse_sana(argv):
    from utils.train_args import parse_train_args
    from train_sana import _add_sana_args, _setup_sana_args
    args = parse_train_args(
        description="test", extra_args_fn=_add_sana_args,
        require_resume_ckpt=False, argv=argv,
    )
    return _setup_sana_args(args)


class TestComparisonArgDefaults(unittest.TestCase):
    """s78: sana VIDEO defaults are the official-parity values that stop the corruption
    (bd g12 root cause), while sana IMAGE defaults stay at shipped behavior — the image
    path is the proven-stable control (bd g12.1) and two of the three parity flags have
    image-mode consumers, so they resolve through the is_video gate in _setup_sana_args."""

    def test_video_defaults_are_official_parity(self):
        args = _parse_sana(["--model_id", VIDEO_MODEL_ID, "--is_video"])
        self.assertEqual(args.sana_video_latent_norm, "wan")   # flipped outright (video-only consumer)
        self.assertEqual(args.sana_latent_sample, "mode")      # gated on is_video
        self.assertEqual(args.sana_flow_shift, 3.0)            # gated on is_video
        self.assertEqual(args.sana_video_vae_dtype, "bf16")    # D4 refuted: bf16 stays the default

    def test_image_defaults_reproduce_shipped_behavior(self):
        args = _parse_sana(["--model_id", VIDEO_MODEL_ID])
        self.assertEqual(args.sana_latent_sample, "sample")
        self.assertIsNone(args.sana_flow_shift)                # no grid rebuild in image mode
        self.assertEqual(args.sana_video_vae_dtype, "bf16")

    def test_pre_fix_video_pipeline_stays_selectable(self):
        """Repro bundle for the g12.1/g12.4 investigation runs."""
        args = _parse_sana(["--model_id", VIDEO_MODEL_ID, "--is_video",
                            "--sana_video_latent_norm", "none",
                            "--sana_latent_sample", "sample",
                            "--sana_flow_shift", "1.0"])
        self.assertEqual(args.sana_video_latent_norm, "none")
        self.assertEqual(args.sana_latent_sample, "sample")
        self.assertEqual(args.sana_flow_shift, 1.0)

    def test_image_mode_can_still_opt_into_parity(self):
        args = _parse_sana(["--model_id", VIDEO_MODEL_ID,
                            "--sana_latent_sample", "mode", "--sana_flow_shift", "3.0"])
        self.assertEqual(args.sana_latent_sample, "mode")
        self.assertEqual(args.sana_flow_shift, 3.0)

    def test_pure_harness_flags_stay_off_by_default(self):
        """Everything that is comparison-only (no fix semantics) must stay unshipped."""
        for argv in (["--model_id", VIDEO_MODEL_ID], ["--model_id", VIDEO_MODEL_ID, "--is_video"]):
            args = _parse_sana(argv)
            self.assertIsNone(args.sana_fixed_timesteps)
            self.assertIsNone(args.sana_dump_dir)
            self.assertEqual(args.sana_harness_video_frames, "ed")
            self.assertIsNone(args.sana_harness_noise_seed)
            self.assertFalse(args.sana_harness_no_tf32)
            self.assertEqual(args.param_drift_every, 0)

    def test_harness_flags_parse_official_values(self):
        args = _parse_sana(["--model_id", VIDEO_MODEL_ID,
                            "--sana_harness_video_frames", "official",
                            "--sana_harness_noise_seed", "123"])
        self.assertEqual(args.sana_harness_video_frames, "official")
        self.assertEqual(args.sana_harness_noise_seed, 123)

    def test_harness_video_frames_rejects_unknown_mode(self):
        with self.assertRaises(SystemExit):
            _parse_sana(["--model_id", VIDEO_MODEL_ID,
                         "--sana_harness_video_frames", "bogus"])

    def test_fixed_timesteps_parsed_to_int_list(self):
        args = _parse_sana(["--model_id", VIDEO_MODEL_ID,
                            "--sana_fixed_timesteps", "5,10, 20"])
        self.assertEqual(args.sana_fixed_timesteps, [5, 10, 20])

    def test_fixed_timesteps_rejects_non_int(self):
        with self.assertRaises(ValueError):
            _parse_sana(["--model_id", VIDEO_MODEL_ID, "--sana_fixed_timesteps", "a,5"])

    def test_fixed_timesteps_rejects_negative(self):
        with self.assertRaises(ValueError):
            _parse_sana(["--model_id", VIDEO_MODEL_ID, "--sana_fixed_timesteps", "7,-1"])

    def test_fixed_timesteps_rejects_empty(self):
        with self.assertRaises(ValueError):
            _parse_sana(["--model_id", VIDEO_MODEL_ID, "--sana_fixed_timesteps", ",,"])


class TestParamDrift(unittest.TestCase):
    """--param_drift_every recorder (bd g12.1): aggregates ONLY trainable tensors."""

    def test_stats_and_csv(self):
        import tempfile as _tf
        from train_sana import _record_param_drift

        tf_m = types.SimpleNamespace()
        tf_m.parameters = lambda: iter([
            torch.tensor([3.0, 4.0], requires_grad=True),          # trainable, l2=5
            torch.tensor([100.0], requires_grad=False),            # frozen: ignored
        ])
        model = types.SimpleNamespace(transformer=tf_m)
        with _tf.TemporaryDirectory() as d:
            row = _record_param_drift(model, 10, None, d)
            self.assertAlmostEqual(row["l2"], 5.0)
            self.assertAlmostEqual(row["mean_abs"], 3.5)
            self.assertEqual(row["max_abs"], 4.0)
            self.assertEqual(row["nonfinite"], 0)
            self.assertEqual(row["trainable_elems"], 2)
            line = open(os.path.join(d, "param_drift.csv")).read().strip().splitlines()
            self.assertEqual(len(line), 2)  # header + row
            self.assertTrue(line[1].startswith("10,") and "5" in line[1])
            row2 = _record_param_drift(model, 20, None, d)  # appends
            line = open(os.path.join(d, "param_drift.csv")).read().strip().splitlines()
            self.assertEqual(len(line), 3)

    def test_nan_counted(self):
        from train_sana import _record_param_drift
        tf_m = types.SimpleNamespace()
        tf_m.parameters = lambda: iter([torch.tensor([float("nan"), 1.0], requires_grad=True)])
        import tempfile as _tf
        with _tf.TemporaryDirectory() as d:
            row = _record_param_drift(types.SimpleNamespace(transformer=tf_m), 1, None, d)
            self.assertEqual(row["nonfinite"], 1)

    def test_default_off(self):
        args = _parse_sana(["--model_id", VIDEO_MODEL_ID])
        self.assertEqual(args.param_drift_every, 0)


class TestTrainingFlowShift(unittest.TestCase):
    """set_training_shift must mirror __init__'s grid math with the given shift."""

    def _sched(self):
        return TrainFlowMatchEulerDiscreteScheduler(
            num_train_timesteps=1000, shift=1.0, use_dynamic_shifting=False)

    def test_shift_rebuild_matches_formula(self):
        sched = self._sched()
        sched.set_training_shift(3.0)
        t = torch.arange(1, 1001, dtype=torch.float32)  # ascending t=1..1000
        sigma = t / 1000
        shifted = 3.0 * sigma / (1.0 + 2.0 * sigma)
        self.assertEqual(sched.shift, 3.0)
        torch.testing.assert_close(sched.timesteps.flip(0), shifted * 1000)
        torch.testing.assert_close(sched.sigmas.flip(0), shifted)
        self.assertAlmostEqual(sched.sigma_max, 1.0, places=6)
        self.assertAlmostEqual(sched.sigma_min, shifted[0].item(), places=6)

    def test_shift_one_matches_init_grid(self):
        fresh = self._sched()
        rebuilt = self._sched()
        rebuilt.set_training_shift(1.0)
        torch.testing.assert_close(rebuilt.timesteps, fresh.timesteps)
        torch.testing.assert_close(rebuilt.sigmas, fresh.sigmas)


class TestEncodeLatents(unittest.TestCase):
    CFG_WAN = types.SimpleNamespace(z_dim=2, latents_mean=[1.0, -2.0], latents_std=[0.5, 4.0])

    def test_video_none_avoids_missing_scaling_factor(self):
        """Legacy repro path (pre-fix 'none' + 'sample'): AutoencoderKLWan has no
        scaling_factor, so the no-normalize path runs as a no-op 1.0 scale — broken
        distribution, but no AttributeError. Callers must pass the resolved args values
        explicitly; the function-signature defaults below are the PRE-FIX values (see
        _encode_latents docstring)."""
        from train_sana import _encode_latents
        base = torch.arange(8, dtype=torch.float32).reshape(1, 2, 1, 2, 2)
        model = _fake_model(True, types.SimpleNamespace(), _FakeKLOutput(base))
        # config intentionally has NO scaling_factor and no latents_* attributes
        result = _encode_latents(model, torch.zeros((1, 3, 1, 4, 4)), torch.device("cpu"))
        self.assertTrue(torch.equal(result, base + 100.0))  # posterior .sample(), unscaled

    def test_flagless_video_defaults_encode_official_latents(self):
        """s78 regression guard: the values a flagless sana VIDEO run actually resolves
        (wan + mode) must produce (mu - latents_mean) / latents_std — the distribution
        SanaVideoPipeline samples from and un-normalizes back out of before decode."""
        from train_sana import _encode_latents
        args = _parse_sana(["--model_id", VIDEO_MODEL_ID, "--is_video"])
        base = torch.arange(8, dtype=torch.float32).reshape(1, 2, 1, 2, 2)
        mean = torch.tensor([1.0, -2.0]).view(1, 2, 1, 1, 1)
        std = torch.tensor([0.5, 4.0]).view(1, 2, 1, 1, 1)
        model = _fake_model(True, self.CFG_WAN, _FakeKLOutput(base))
        result = _encode_latents(model, torch.zeros((1, 3, 1, 4, 4)), torch.device("cpu"),
                                 video_latent_norm=args.sana_video_latent_norm,
                                 latent_sample=args.sana_latent_sample)
        # .mode() == base (no posterior noise), then per-channel wan normalization
        torch.testing.assert_close(result, (base - mean) / std)

    def test_flagless_image_defaults_keep_posterior_sample(self):
        """s78 gate guard: a flagless sana IMAGE run with a latent_dist VAE must still
        take posterior .sample() (the shipped, proven-stable image behavior)."""
        from train_sana import _encode_latents
        args = _parse_sana(["--model_id", VIDEO_MODEL_ID])
        base = torch.arange(8, dtype=torch.float32).reshape(1, 2, 2, 2)
        cfg = types.SimpleNamespace(scaling_factor=0.5)
        model = _fake_model(False, cfg, _FakeKLOutput(base))
        result = _encode_latents(model, torch.zeros((1, 3, 4, 4)), torch.device("cpu"),
                                 video_latent_norm=args.sana_video_latent_norm,
                                 latent_sample=args.sana_latent_sample)
        torch.testing.assert_close(result, (base + 100.0) * 0.5)

    def test_video_wan_norm_with_mode(self):
        from train_sana import _encode_latents
        base = torch.arange(8, dtype=torch.float32).reshape(1, 2, 1, 2, 2)
        mean = torch.tensor([1.0, -2.0]).view(1, 2, 1, 1, 1)
        std = torch.tensor([0.5, 4.0]).view(1, 2, 1, 1, 1)
        model = _fake_model(True, self.CFG_WAN, _FakeKLOutput(base))
        result = _encode_latents(model, torch.zeros((1, 3, 1, 4, 4)), torch.device("cpu"),
                                 video_latent_norm="wan", latent_sample="mode")
        torch.testing.assert_close(result, (base - mean) / std)

    def test_image_mode_unchanged(self):
        """Image mode (AutoencoderDC .latent output) must still multiply by
        scaling_factor exactly as shipped."""
        from train_sana import _encode_latents
        lat = torch.ones(1, 4, 2, 2)
        cfg = types.SimpleNamespace(scaling_factor=0.125)
        model = _fake_model(False, cfg, _FakeDCOutput(lat))
        result = _encode_latents(model, torch.zeros((1, 3, 4, 4)), torch.device("cpu"))
        torch.testing.assert_close(result, lat * 0.125)


class TestFixedTimestepDraw(unittest.TestCase):
    def _model(self):
        grid = torch.linspace(1000, 1, 1000, dtype=torch.float32)
        return types.SimpleNamespace(noise_scheduler=types.SimpleNamespace(
            timesteps=grid, config=types.SimpleNamespace(num_train_timesteps=1000)))

    def test_cycles_through_list_and_overrides_stratified(self):
        from train_sana import _draw_stratified_timesteps
        tv = types.SimpleNamespace()
        args = types.SimpleNamespace(sana_fixed_timesteps=[0, 999],
                                     timesteps_multirank_stratified=True)
        first = _draw_stratified_timesteps(4, tv, self._model(), args, torch.device("cpu"))
        # index 0 -> grid[999]=1.0 ; index 999 -> grid[0]=1000.0 (reversed lookup)
        torch.testing.assert_close(first.cpu(), torch.tensor([1.0, 1000.0, 1.0, 1000.0]))
        self.assertEqual(tv._fixed_timestep_cursor, 4)
        second = _draw_stratified_timesteps(2, tv, self._model(), args, torch.device("cpu"))
        torch.testing.assert_close(second.cpu(), torch.tensor([1.0, 1000.0]))
        self.assertEqual(tv._fixed_timestep_cursor, 6)

    def test_unset_falls_through(self):
        from train_sana import _draw_stratified_timesteps
        tv = types.SimpleNamespace()
        args = types.SimpleNamespace(sana_fixed_timesteps=None,
                                     timesteps_multirank_stratified=False)
        drawn = _draw_stratified_timesteps(3, tv, self._model(), args, torch.device("cpu"))
        self.assertEqual(drawn.shape, (3,))
        self.assertFalse(hasattr(tv, "_fixed_timestep_cursor"))


class TestSigmaScheduleDump(unittest.TestCase):
    def test_writes_npz_when_dir_set(self):
        from train_sana import _maybe_dump_sigma_schedule
        sched = TrainFlowMatchEulerDiscreteScheduler(num_train_timesteps=1000, shift=1.0)
        sched.set_training_shift(8.0)
        with tempfile.TemporaryDirectory() as d:
            args = types.SimpleNamespace(sana_dump_dir=d)
            _maybe_dump_sigma_schedule(args, sched)
            data = np.load(os.path.join(d, "sigma_schedule.npz"))
            self.assertEqual(data["sigmas"].shape, (1000,))
            self.assertEqual(float(data["shift"]), 8.0)

    def test_noop_when_unset(self):
        from train_sana import _maybe_dump_sigma_schedule
        _maybe_dump_sigma_schedule(types.SimpleNamespace(sana_dump_dir=None), None)


class TestShippedVideoConfigs(unittest.TestCase):
    """2up.2 work items 4 & 5: the video JSONs must load cleanly."""

    def test_sample_prompts_sanavideo_is_valid_json(self):
        with open(os.path.join(REPO_ROOT, "sample_prompts_sanavideo.json"), encoding="utf-8") as f:
            data = json.load(f)
        self.assertTrue(len(data["samples"]) > 0)
        for sample in data["samples"]:
            has_prompt = isinstance(sample.get("prompt"), str) and sample["prompt"].strip()
            self.assertTrue(has_prompt or sample.get("random_caption"),
                            f"sample entry needs a non-empty prompt or random_caption: {sample}")

    def test_video_config_optimizer_file_exists(self):
        with open(os.path.join(REPO_ROOT, "train_sana_video.json"), encoding="utf-8") as f:
            cfg = json.load(f)
        opt_path = os.path.join(REPO_ROOT, cfg["optimizer_config"])
        self.assertTrue(os.path.isfile(opt_path),
                        f"optimizer_config {cfg['optimizer_config']} missing from repo root")

    def test_video_config_sample_prompts_file_exists(self):
        with open(os.path.join(REPO_ROOT, "train_sana_video.json"), encoding="utf-8") as f:
            cfg = json.load(f)
        self.assertTrue(os.path.isfile(os.path.join(REPO_ROOT, cfg["sample_prompts"])))

    def test_video_config_does_not_pin_the_fixed_defaults(self):
        """s78: the fix is in the DEFAULTS, so the shipped video config must not pin the
        parity flags — pinning them would make a flagless run prove nothing about defaults.
        (It pinned sana_* values during the investigation; stripped 2026-11-03.)"""
        with open(os.path.join(REPO_ROOT, "train_sana_video.json"), encoding="utf-8") as f:
            cfg = json.load(f)
        pinned = {k: cfg[k] for k in cfg if k.startswith("sana_")}
        self.assertEqual(pinned, {}, f"train_sana_video.json pins harness keys: {pinned}")
        self.assertTrue(cfg["is_video"], "the strip test only means something for video config")
        self.assertEqual(cfg["te_quantization"], "int4")   # shipped production regime, untouched
        self.assertEqual(cfg["cond_dropout"], 0.1)

    def test_video_vae_dtype_flag_reaches_model_load(self):
        """--sana_video_vae_dtype fp32 casts the video VAE; default leaves it bf16."""
        # load_sana_model wiring is GPU-only, so assert on the argparse surface:
        args = _parse_sana(["--model_id", VIDEO_MODEL_ID, "--is_video",
                            "--sana_video_vae_dtype", "fp32"])
        self.assertEqual(args.sana_video_vae_dtype, "fp32")


if __name__ == "__main__":
    unittest.main()
