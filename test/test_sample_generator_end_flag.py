"""Unit tests for the generate_end_samples sample-generator flag (bd g12.mym).

Mirrors the generate_pretrain_samples mechanism: the flag lives on
SampleGenerator, is read from the sample-prompts JSON, and defaults to TRUE
(end-of-run generation stays shipped behavior unless a run opts out).
"""
import json
import os
import shutil
import tempfile
import unittest

from utils.sample_generator import SampleGenerator


class TestGenerateEndSamplesFlag(unittest.TestCase):

    def setUp(self):
        self.tmp = tempfile.mkdtemp()

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _gen(self, cfg: dict) -> SampleGenerator:
        path = os.path.join(self.tmp, "sample_prompts.json")
        with open(path, "w", encoding="utf-8") as f:
            json.dump(cfg, f)
        return SampleGenerator(log_folder=self.tmp, log_writer=None,
                               config_file_path=path)

    def test_default_is_true_when_key_absent(self):
        gen = self._gen({"samples": [{"prompt": "a test cat"}]})
        self.assertTrue(gen.generate_end_samples)
        # shipped pretrain behavior remains opt-in (False)
        self.assertFalse(gen.generate_pretrain_samples)

    def test_json_can_disable_end_samples(self):
        gen = self._gen({"generate_end_samples": False,
                         "samples": [{"prompt": "a test cat"}]})
        self.assertFalse(gen.generate_end_samples)

    def test_json_can_enable_end_samples_explicitly(self):
        gen = self._gen({"generate_end_samples": True,
                         "samples": [{"prompt": "a test cat"}]})
        self.assertTrue(gen.generate_end_samples)


if __name__ == "__main__":
    unittest.main()
