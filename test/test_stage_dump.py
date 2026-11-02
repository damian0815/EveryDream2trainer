"""Unit tests for the 10-stage comparison-harness dumps and the stage diff
comparator (bead 2up.3). No GPU required; pure CPU tensors.

Covers the acceptance criteria that can run locally:
- sidecar schema + file naming,
- no-op contract when disabled,
- per-stage dump cap,
- dumps consume no RNG (training behavior unchanged),
- unknown stage names raise (the win of string enums over numeric ids),
- comparator: self-diff matches; injected divergence is reported as the FIRST
  divergent stage in pipeline order.
"""
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import torch

from utils import stage_dump
from utils.stage_dump import Stage

REPO_ROOT = Path(__file__).resolve().parent.parent
DIFF_SCRIPT = REPO_ROOT / "scripts" / "sana_stage_diff.py"


class TestStageDump(unittest.TestCase):

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        stage_dump.set_dump_dir(self.tmp.name)

    def tearDown(self):
        stage_dump.set_dump_dir(None)
        self.tmp.cleanup()

    def _files(self):
        return sorted(p.name for p in Path(self.tmp.name).iterdir())

    def test_writes_tensor_and_sidecar_with_schema(self):
        stage_dump.set_current_step(7)
        t = torch.arange(6, dtype=torch.float32).reshape(2, 3)
        stage_dump.dump_stage(t, Stage.NOISE)
        stem = Path(self.tmp.name) / "05_noise_0000"
        self.assertTrue(stem.with_suffix(".pt").is_file())
        meta = json.loads(stem.with_suffix(".json").read_text(encoding="utf-8"))
        self.assertEqual(meta["stage"], "noise")
        self.assertEqual(meta["stage_index"], 5)
        self.assertEqual(meta["step"], 7)
        self.assertEqual(meta["shape"], [2, 3])
        self.assertEqual(meta["dtype"], "torch.float32")
        self.assertAlmostEqual(meta["mean"], t.mean().item())
        self.assertAlmostEqual(meta["min"], 0.0)
        self.assertAlmostEqual(meta["max"], 5.0)

    def test_numpy_stage_and_sub_suffix_naming(self):
        import numpy as np
        arr = np.zeros((4, 8, 8, 3), dtype=np.uint8)
        stage_dump.dump_stage(arr, Stage.FRAMES_PYAV)
        mask = torch.ones(2, 5, dtype=torch.bool)
        stage_dump.dump_stage(mask, Stage.PROMPT_EMBEDS, sub="mask")
        names = self._files()
        self.assertIn("01_frames_pyav_0000.pt", names)
        self.assertIn("08_prompt_embeds_mask_0000.pt", names)

    def test_disabled_is_noop(self):
        stage_dump.set_dump_dir(None)
        stage_dump.dump_stage(torch.zeros(3), Stage.NOISE)
        self.assertEqual(self._files(), [])

    def test_per_stage_cap_enforced(self):
        stage_dump.set_dump_dir(self.tmp.name, per_stage_cap=3)
        for i in range(10):
            stage_dump.dump_stage(torch.full((2,), float(i)), Stage.NOISE)
        pts = [p for p in Path(self.tmp.name).glob("*.pt")]
        self.assertEqual(len(pts), 3)

    def test_dumps_consume_no_rng(self):
        def draw_sequence(dump: bool):
            stage_dump.set_dump_dir(self.tmp.name if dump else None)
            torch.manual_seed(123)
            a = torch.randn(4)
            if dump:
                stage_dump.dump_stage(a, Stage.NOISE)  # insert between draws
                stage_dump.dump_stage(a * 2, Stage.LATENTS_SCALED)
            return torch.randn(4)

        self.assertTrue(torch.equal(draw_sequence(False), draw_sequence(True)))

    def test_unknown_stage_raises(self):
        with self.assertRaises(ValueError):
            stage_dump.dump_stage(torch.zeros(1), 42)  # numeric ids are gone
        with self.assertRaises(ValueError):
            stage_dump.dump_stage(torch.zeros(1), "not_a_stage")


class TestStageDiff(unittest.TestCase):

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir_a = Path(self.tmp.name) / "a"
        self.dir_b = Path(self.tmp.name) / "b"
        stage_dump.set_dump_dir(self.dir_a)
        self._emit_pair(torch.randn(2, 4))

    def tearDown(self):
        stage_dump.set_dump_dir(None)
        self.tmp.cleanup()

    def _emit_pair(self, tensor):
        """Emit an identical VAE_ENCODE_RAW + LATENTS_SCALED stage set into dir_a,
        then into dir_b with an optionally perturbed latents stage."""
        stage_dump.dump_stage(tensor, Stage.VAE_ENCODE_RAW)
        stage_dump.dump_stage(tensor * 0.5, Stage.LATENTS_SCALED)
        stage_dump.set_dump_dir(self.dir_b)
        stage_dump.dump_stage(tensor, Stage.VAE_ENCODE_RAW)
        stage_dump.dump_stage(tensor * 0.5, Stage.LATENTS_SCALED)
        stage_dump.set_dump_dir(self.dir_a)

    def _run(self, *args):
        return subprocess.run([sys.executable, str(DIFF_SCRIPT), *args],
                              capture_output=True, text=True)

    def test_self_diff_all_match(self):
        proc = self._run(self.dir_a, self.dir_a)
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        self.assertIn("first divergent stage: NONE", proc.stdout)

    def test_identical_pair_all_match(self):
        proc = self._run(self.dir_a, self.dir_b)
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)

    def test_first_divergent_stage_is_earliest_in_pipeline_order(self):
        # perturb BOTH stages in dir_b; the earliest pipeline stage (vae_encode_raw)
        # must be the named divergence even though a later stage differs too.
        for stem in ("03_vae_encode_raw_0000", "04_latents_scaled_0000"):
            t = torch.load(Path(self.dir_b) / f"{stem}.pt")
            torch.save(t + 1.0, Path(self.dir_b) / f"{stem}.pt")
        proc = self._run(self.dir_a, self.dir_b)
        self.assertEqual(proc.returncode, 1)
        self.assertIn("first divergent stage: vae_encode_raw", proc.stdout)

    def test_missing_stage_is_divergent_unless_allowed(self):
        stage_dump.set_dump_dir(self.dir_b)
        stage_dump.dump_stage(torch.randn(3), Stage.NOISE)  # only exists in B
        stage_dump.set_dump_dir(self.dir_a)
        proc = self._run(self.dir_a, self.dir_b)
        self.assertEqual(proc.returncode, 1)
        self.assertIn("MISSING_ON_A", proc.stdout)
        proc = self._run(self.dir_a, self.dir_b, "--allow-missing")
        self.assertEqual(proc.returncode, 0, proc.stdout)


if __name__ == "__main__":
    unittest.main()
