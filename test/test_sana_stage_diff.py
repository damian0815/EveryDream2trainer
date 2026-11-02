"""Unit tests for the 2up.3 comparison harness: sana_stage_diff comparator
and the ED<->official sigma-grid index parity used by debug/sana_ref
/run_official_step.py. No GPU required.
"""
import importlib.util
import json
import os
import pathlib
import shutil
import tempfile
import unittest

import torch

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]


def _load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


stage_dump = _load_module("stage_dump_under_test", REPO_ROOT / "utils" / "stage_dump.py")
sd = _load_module("sana_stage_diff_under_test", REPO_ROOT / "scripts" / "sana_stage_diff.py")
official_runner = _load_module(
    "run_official_step_under_test", REPO_ROOT / "debug" / "sana_ref" / "run_official_step.py")


class TestStageDiffComparator(unittest.TestCase):
    def setUp(self):
        self.tmp = pathlib.Path(tempfile.mkdtemp())
        self.dir_a = self.tmp / "a"
        self.dir_b = self.tmp / "b"
        self.dir_a.mkdir(); self.dir_b.mkdir()

    def tearDown(self):
        stage_dump.set_dump_dir(None)
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _dump(self, d, tensor, stage, sub=""):
        stage_dump.set_dump_dir(str(d))
        stage_dump.dump_stage(tensor, stage, sub=sub)

    def test_identical_dirs_match(self):
        t = torch.arange(24, dtype=torch.float32).view(2, 3, 4)
        for d in (self.dir_a, self.dir_b):
            self._dump(d, t, stage_dump.Stage.NOISE)
            self._dump(d, (t > 5).to(torch.int64), stage_dump.Stage.PROMPT_EMBEDS, sub="mask")
        self.assertEqual(sd.compare(self.dir_a, self.dir_b, None, False), 0)

    def test_self_diff_matches(self):
        t = torch.randn(3, 4)
        self._dump(self.dir_a, t, stage_dump.Stage.NOISE)
        self.assertEqual(sd.compare(self.dir_a, self.dir_a, None, False), 0)

    def test_cross_dtype_same_values_is_divergent(self):
        """The dtype gap itself is a finding: bf16 vs fp32 of the same logical
        values must report CROSS-DTYPE and fail, not silently pass."""
        t = torch.linspace(-1, 1, 64, dtype=torch.float32)
        self._dump(self.dir_a, t.to(torch.bfloat16), stage_dump.Stage.NOISE)
        self._dump(self.dir_b, t, stage_dump.Stage.NOISE)
        self.assertEqual(sd.compare(self.dir_a, self.dir_b, None, False), 1)

    def test_cross_dtype_small_values_within_looser_tol_flagged_by_dtype(self):
        tiny_a = torch.zeros(8, dtype=torch.bfloat16)
        tiny_b = torch.zeros(8, dtype=torch.float32)
        self._dump(self.dir_a, tiny_a, stage_dump.Stage.NOISE)
        self._dump(self.dir_b, tiny_b, stage_dump.Stage.NOISE)
        # exact numerically, but still divergent due to dtype
        self.assertEqual(sd.compare(self.dir_a, self.dir_b, None, False), 1)

    def test_float32_within_auto_tol_matches(self):
        t = torch.arange(16, dtype=torch.float32)
        self._dump(self.dir_a, t, stage_dump.Stage.NOISE)
        self._dump(self.dir_b, t + 1e-6, stage_dump.Stage.NOISE)
        self.assertEqual(sd.compare(self.dir_a, self.dir_b, None, False), 0)

    def test_float32_beyond_auto_tol_diverges(self):
        t = torch.arange(16, dtype=torch.float32)
        self._dump(self.dir_a, t, stage_dump.Stage.NOISE)
        self._dump(self.dir_b, t + 1e-3, stage_dump.Stage.NOISE)
        self.assertEqual(sd.compare(self.dir_a, self.dir_b, None, False), 1)

    def test_atol_override(self):
        t = torch.arange(16, dtype=torch.float32)
        self._dump(self.dir_a, t, stage_dump.Stage.NOISE)
        self._dump(self.dir_b, t + 1e-3, stage_dump.Stage.NOISE)
        self.assertEqual(sd.compare(self.dir_a, self.dir_b, 1e-2, False), 0)

    def test_shape_mismatch_diverges(self):
        self._dump(self.dir_a, torch.zeros(3, 4), stage_dump.Stage.NOISE)
        self._dump(self.dir_b, torch.zeros(4, 4), stage_dump.Stage.NOISE)
        self.assertEqual(sd.compare(self.dir_a, self.dir_b, None, False), 1)

    def test_missing_stage(self):
        self._dump(self.dir_a, torch.zeros(3), stage_dump.Stage.NOISE)
        self._dump(self.dir_a, torch.zeros(3), stage_dump.Stage.LOSS_TARGET)
        self._dump(self.dir_b, torch.zeros(3), stage_dump.Stage.NOISE)
        self.assertEqual(sd.compare(self.dir_a, self.dir_b, None, False), 1)
        self.assertEqual(sd.compare(self.dir_a, self.dir_b, None, True), 0)

    def test_no_dumps_returns_2(self):
        self.assertEqual(sd.compare(self.dir_a, self.dir_b, None, False), 2)

    def test_non_sidecar_jsons_ignored(self):
        """runner_summary.json (or any stage-less JSON) must not break pairing."""
        t = torch.zeros(4)
        self._dump(self.dir_a, t, stage_dump.Stage.NOISE)
        self._dump(self.dir_b, t, stage_dump.Stage.NOISE)
        (self.dir_a / "runner_summary.json").write_text('{"clip": "x"}')
        self.assertEqual(sd.compare(self.dir_a, self.dir_b, None, False), 0)

    def test_first_divergent_names_earliest_stage(self):
        # noise (stage 5) matches; latents_scaled (stage 4) diverges first
        z = torch.arange(8, dtype=torch.float32)
        self._dump(self.dir_a, z, stage_dump.Stage.LATENTS_SCALED)
        self._dump(self.dir_a, z, stage_dump.Stage.NOISE)
        self._dump(self.dir_b, z + 1.0, stage_dump.Stage.LATENTS_SCALED)
        self._dump(self.dir_b, z, stage_dump.Stage.NOISE)
        self.assertEqual(sd.compare(self.dir_a, self.dir_b, None, False), 1)

    def test_int_dtypes_exact(self):
        self._dump(self.dir_a, torch.ones(4, dtype=torch.int64), stage_dump.Stage.PROMPT_EMBEDS, sub="mask")
        self._dump(self.dir_b, torch.ones(4, dtype=torch.int64), stage_dump.Stage.PROMPT_EMBEDS, sub="mask")
        self.assertEqual(sd.compare(self.dir_a, self.dir_b, None, False), 0)
        self._dump(self.dir_b, torch.full((4,), 2, dtype=torch.int64), stage_dump.Stage.PROMPT_EMBEDS, sub="mask")
        # dir_b now has two 'mask' entries vs one in dir_a -> count mismatch
        self.assertEqual(sd.compare(self.dir_a, self.dir_b, None, False), 1)


class TestOfficialSigmaGridParity(unittest.TestCase):
    """ED grid index i and official grid index i+1 must reference the SAME
    base sigma: ED's set_training_shift grid is 1000..1 (sigma = t/1000,
    descending); official linear_flow sigmas = 1 - linspace(1.0, 0.001, N)
    (ascending 0..0.999). ED reversed index: sigmas_desc[N-1-i] = (i+1)/N."""

    def test_index_mapping_base_sigma(self):
        from core.flow_match_model import TrainFlowMatchEulerDiscreteScheduler
        sched = TrainFlowMatchEulerDiscreteScheduler(
            num_train_timesteps=1000, shift=1.0, use_dynamic_shifting=False)
        sched.set_training_shift(1.0)  # unshifted: timesteps are exactly the grid
        _, sigmas_base, _ = official_runner.official_sigma_grids(1.0, num_steps=1000)
        for i in (0, 1, 400, 998):
            ours_t = sched.timesteps[999 - i]                 # ED reversed lookup
            ours_sigma = float(ours_t) / 1000.0
            official_sigma = float(sigmas_base[i + 1])        # official ascending
            self.assertAlmostEqual(ours_sigma, official_sigma, places=5,
                                   msg=f"index {i} vs {i+1}")

    def test_shifted_grid_matches_after_shift(self):
        from core.flow_match_model import TrainFlowMatchEulerDiscreteScheduler
        sched = TrainFlowMatchEulerDiscreteScheduler(
            num_train_timesteps=1000, shift=1.0, use_dynamic_shifting=False)
        sched.set_training_shift(3.0)
        _, _, timestep_map = official_runner.official_sigma_grids(3.0, num_steps=1000)
        for i in (0, 1, 400, 998):
            ours_t = float(sched.timesteps[999 - i])          # sigma'*1000 fp32
            official_t = float(timestep_map[i + 1])           # sigma'*1000 fp64
            self.assertAlmostEqual(ours_t, official_t, delta=1e-2)
            # the official MODEL timestep is .long()-truncated:
            self.assertLessEqual(abs(ours_t - int(official_t)), 1.0 + 1e-6)

    def test_official_grid_endpoints(self):
        _, sigmas, tmap = official_runner.official_sigma_grids(1.0, num_steps=1000)
        self.assertAlmostEqual(float(sigmas[0]), 0.0, places=9)
        self.assertAlmostEqual(float(sigmas[-1]), 0.999, places=9)
        self.assertAlmostEqual(float(tmap[-1]), 999.0, places=6)

    def test_fixed_draw_through_ours_matches_official_map(self):
        from train_sana import _draw_stratified_timesteps
        from core.flow_match_model import TrainFlowMatchEulerDiscreteScheduler
        sched = TrainFlowMatchEulerDiscreteScheduler(
            num_train_timesteps=1000, shift=1.0, use_dynamic_shifting=False)
        sched.set_training_shift(3.0)
        model = type("M", (), {"noise_scheduler": sched})()
        tv = type("TV", (), {})()
        args = type("A", (), {"sana_fixed_timesteps": [400],
                              "timesteps_multirank_stratified": True})()
        t = _draw_stratified_timesteps(1, tv, model, args, torch.device("cpu"))
        _, _, timestep_map = official_runner.official_sigma_grids(3.0, num_steps=1000)
        self.assertAlmostEqual(float(t[0]), float(timestep_map[401]), delta=1e-2)


if __name__ == "__main__":
    unittest.main()
