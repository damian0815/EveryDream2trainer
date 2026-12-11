"""Unit tests for the disabled-sampling sentinel (bd at0 speed-ups).

--sample_prompts "" / "None" must turn off ALL sampling: no prompt loading,
no random-caption fallback, should_generate_samples always False, and
core.generate_samples must return before building any inference pipe.
"""
import unittest

from utils.sample_generator import SampleGenerator


def _gen(config_file_path):
    return SampleGenerator(log_folder="/tmp/at0_disabled_test",
                           log_writer=None, config_file_path=config_file_path)


class TestSampleGenerationDisabled(unittest.TestCase):

    def test_empty_string_disables(self):
        gen = _gen("")
        self.assertTrue(gen.disabled)
        self.assertEqual(gen.sample_requests, [])

    def test_none_sentinel_disables(self):
        for sentinel in ("None", "none", " NONE "):
            gen = _gen(sentinel)
            self.assertTrue(gen.disabled, msg=sentinel)

    def test_should_generate_samples_always_false(self):
        gen = _gen("")
        self.assertFalse(gen.should_generate_samples(global_step=249, local_step=249))
        self.assertFalse(gen.should_generate_samples(global_step=0, local_step=0))

    def test_reload_config_cannot_revive_random_captions(self):
        gen = _gen("")
        gen.update_random_captions(["a caption", "another caption"])
        gen.reload_config()
        self.assertEqual(gen.sample_requests, [])

    def test_real_path_is_not_disabled(self):
        gen = _gen("sample_prompts.txt")  # missing file: warns, falls back — NOT disabled
        self.assertFalse(gen.disabled)

    def test_core_generate_samples_short_circuits(self):
        from core import sample_generation
        gen = _gen("")

        class _Boom:
            def __getattr__(self, name):
                raise AssertionError(f"model touched while sampling disabled: {name}")

        sample_generation.generate_samples(
            model=_Boom(), sample_generator=gen, global_step=1, batch=None,
            args=_Boom(), device="cpu", log_folder="/tmp", log_time=None,
            train_dtype=None, vae_dtype=None)  # must not raise


if __name__ == "__main__":
    unittest.main()
