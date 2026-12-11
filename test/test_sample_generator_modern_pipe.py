"""Sample-generator contracts for spec-driven (modern) bases (bd EveryDream2trainer-1qe).

Modern-base *loading* was validated end-to-end (bd s6t.6, at0, 8pz); modern-base
*sampling* was not, because generate_samples() wraps its whole loop in
try/except and reports "caught exception" instead of failing the run. Two legacy
assumptions were enough to make every Z-Image sample silently disappear:

  * Compel is an SD-era prompt encoder. Building it for a pipeline whose model
    conditions its own prompts hands the transformer embeds it never saw.
  * diffusers pipelines take explicit signatures, so the SD3-era pooled /
    guidance_rescale extras are a TypeError on ZImagePipeline.

Both decisions are pure logic: no GPU, no checkpoint, no downloads.
"""
import json
import os
import shutil
import sys
import tempfile
import types
import unittest

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import utils.sample_generator as sg  # noqa: E402
from utils.sample_generator import SampleGenerator  # noqa: E402


class ModernPipeline:
    """Shaped like ZImagePipeline: raw prompts in, no pooled conditioning, no
    guidance_rescale, no use_resolution_binning."""

    def __init__(self):
        self.device = torch.device("cpu")
        self.scheduler = types.SimpleNamespace(config={})

    def __call__(self, prompt=None, negative_prompt=None, num_inference_steps=50,
                 guidance_scale=5.0, generator=None, height=None, width=None,
                 num_images_per_prompt=1, max_sequence_length=512):
        raise AssertionError("the pipeline must not run in these tests")


class PooledPipeline:
    """Shaped like StableDiffusion3Pipeline: takes the SD3-era extras."""

    def __call__(self, prompt=None, prompt_embeds=None, negative_prompt=None,
                 negative_prompt_embeds=None, pooled_prompt_embeds=None,
                 negative_pooled_prompt_embeds=None, guidance_rescale=0.0,
                 num_inference_steps=50, guidance_scale=7.5, generator=None,
                 height=None, width=None, num_images_per_prompt=1):
        raise AssertionError("the pipeline must not run in these tests")


class VariadicPipeline:
    """A __call__ that takes **kwargs -- nothing may be dropped."""

    def __call__(self, prompt=None, **kwargs):
        raise AssertionError("the pipeline must not run in these tests")


class TestSampleGeneratorModernPipe(unittest.TestCase):

    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        path = os.path.join(self.tmp, "sample_prompts.json")
        with open(path, "w", encoding="utf-8") as f:
            json.dump({"samples": [{"prompt": "a cat toy on a desk"}]}, f)
        self.gen = SampleGenerator(log_folder=self.tmp, log_writer=None,
                                   config_file_path=path)
        self.gen.guidance_rescale = 0

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    # ---- defaults ----------------------------------------------------------

    def test_fresh_generator_uses_legacy_conventions(self):
        """The flag is off until a spec-driven model builds a pipe, so the legacy
        SD/SDXL driver (train.py) keeps its Compel behavior untouched."""
        self.assertFalse(self.gen.self_conditioning_pipe)
        self.assertTrue(self.gen.use_compel)

    # ---- Compel ------------------------------------------------------------

    def test_self_conditioning_pipe_gets_no_compel(self):
        self.gen.self_conditioning_pipe = True
        self.assertIsNone(self.gen._compel_for(ModernPipeline()),
                          msg="a spec-driven pipeline encodes its own prompts")

    def test_legacy_pipe_still_gets_compel(self):
        sentinel = object()
        original = sg.CompelForSD
        sg.CompelForSD = lambda pipe: sentinel
        try:
            self.gen.self_conditioning_pipe = False
            self.assertIs(self.gen._compel_for(ModernPipeline()), sentinel)
        finally:
            sg.CompelForSD = original

    # ---- autocast ----------------------------------------------------------

    def test_self_conditioning_pipe_runs_without_fp16_autocast(self):
        """The pipeline is already at its dtype policy; autocast would introduce a
        float16 no module owns (the VAE decoder mismatch that killed Z-Image
        sampling)."""
        self.gen.self_conditioning_pipe = True
        self.assertFalse(self.gen._use_autocast(ModernPipeline()))

    def test_legacy_pipe_keeps_autocast(self):
        self.gen.self_conditioning_pipe = False
        self.assertTrue(self.gen._use_autocast(ModernPipeline()))

    # ---- kwargs ------------------------------------------------------------

    def _kwargs(self, pipe, size=(1024, 1024)):
        return self.gen._call_kwargs(
            pipe, size=size, video_kwargs={},
            image_kwargs=dict(num_images_per_prompt=1),
            embeds=None, pooled_prompt_embeds=torch.zeros(1), negative_embeds=None,
            negative_pooled_embeds=torch.zeros(1), prompt=["a cat toy"],
            negative_prompt=["blurry"], num_inference_steps=9, cfg=0.0,
            generators=[torch.Generator()])

    def test_unsupported_legacy_extras_are_dropped(self):
        kwargs = self._kwargs(ModernPipeline())
        for unsupported in ("pooled_prompt_embeds", "negative_pooled_prompt_embeds",
                            "guidance_rescale", "use_resolution_binning",
                            "prompt_embeds", "negative_prompt_embeds"):
            self.assertNotIn(unsupported, kwargs,
                             msg=f"{unsupported} would raise TypeError in ZImagePipeline")
        self.assertEqual(kwargs["prompt"], ["a cat toy"])
        self.assertEqual(kwargs["num_inference_steps"], 9)
        self.assertEqual(kwargs["guidance_scale"], 0.0)
        self.assertEqual((kwargs["width"], kwargs["height"]), (1024, 1024))
        self.assertEqual(kwargs["num_images_per_prompt"], 1)

    def test_supported_extras_are_kept(self):
        kwargs = self._kwargs(PooledPipeline())
        self.assertIn("pooled_prompt_embeds", kwargs)
        self.assertIn("negative_pooled_prompt_embeds", kwargs)
        self.assertIn("guidance_rescale", kwargs)
        self.assertIn("prompt_embeds", kwargs)

    def test_variadic_signature_passes_everything_through(self):
        kwargs = self._kwargs(VariadicPipeline())
        self.assertIn("pooled_prompt_embeds", kwargs)
        self.assertIn("guidance_rescale", kwargs)

    def test_full_legacy_set_survives_a_complete_signature(self):
        """A dropped keyword is a silent conditioning change, so nothing may go
        missing on a pipeline that accepts the whole set."""
        kwargs = self._kwargs(PooledPipeline())
        expected = {"prompt", "prompt_embeds", "negative_prompt",
                    "negative_prompt_embeds", "num_inference_steps", "guidance_scale",
                    "generator", "width", "height", "num_images_per_prompt",
                    "pooled_prompt_embeds", "negative_pooled_prompt_embeds",
                    "guidance_rescale"}
        self.assertEqual(set(kwargs), expected)


if __name__ == "__main__":
    unittest.main()
