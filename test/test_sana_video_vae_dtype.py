"""Unit tests for the true-float32 video-VAE reload (bead g12.7).

No GPU required: fake pipes + an injected VAE class exercise both load regimes
(device_map-dispatched under shipped te_quantization int4, and plain undistributed
CPU load under te_quantization none) plus the no-silent-degradation contract:
--sana_video_vae_dtype fp32 must end in a float32 VAE or a loud RuntimeError —
never in a bf16 VAE and a warning (the bug that invalidated the g12.4 probe).

Related: model/sana_training_model.py::_ensure_video_vae_fp32,
doc/SANA_VIDEO_DEBUG.md suspects #4 / D4 / D4b.
"""
import types
import unittest

import torch

from model.sana_training_model import _ensure_video_vae_fp32, _is_dispatched


class _FakeVae(torch.nn.Module):
    """Minimal stand-in for AutoencoderKLWan; records .to() calls."""

    def __init__(self, dtype=torch.bfloat16):
        super().__init__()
        self.proj = torch.nn.Linear(2, 2, dtype=dtype)
        self.to_calls = []

    def to(self, *args, **kwargs):
        self.to_calls.append((args, kwargs))
        return super().to(*args, **kwargs)


class _FakeAutoencoderKLWan:
    """Injected replacement for diffusers.AutoencoderKLWan.from_pretrained."""

    result = None
    raises = None
    calls = None

    @classmethod
    def reset(cls):
        cls.result = None
        cls.raises = None
        cls.calls = []

    @classmethod
    def from_pretrained(cls, model_id, subfolder=None, torch_dtype=None):
        cls.calls.append({"model_id": model_id, "subfolder": subfolder, "torch_dtype": torch_dtype})
        if cls.raises is not None:
            raise cls.raises
        return cls.result


def _dispatched(module):
    module._hf_hook = types.SimpleNamespace()
    return module


class TestEnsureVideoVaeFp32(unittest.TestCase):

    def setUp(self):
        _FakeAutoencoderKLWan.reset()

    def _call(self, pipe):
        _ensure_video_vae_fp32(pipe, "some/model-id", vae_cls=_FakeAutoencoderKLWan)

    def test_dispatched_vae_is_replaced_by_true_fp32(self):
        """The g12.7 bug case: device_map-dispatched bf16 VAE must now get a real fp32 rebuild."""
        old = _dispatched(_FakeVae(torch.bfloat16))
        _FakeAutoencoderKLWan.result = _FakeVae(torch.float32)
        pipe = types.SimpleNamespace(vae=old)
        with self.assertLogs(level="INFO") as logs:
            self._call(pipe)

        self.assertIs(pipe.vae, _FakeAutoencoderKLWan.result)
        self.assertEqual(pipe.vae.proj.weight.dtype, torch.float32)
        self.assertFalse(_is_dispatched(pipe.vae))
        self.assertEqual(
            _FakeAutoencoderKLWan.calls[-1],
            {"model_id": "some/model-id", "subfolder": "vae", "torch_dtype": torch.float32},
        )
        self.assertTrue(any("re-loaded in float32" in m for m in logs.output))
        self.assertTrue(any("device_map-dispatched" in m for m in logs.output))
        self.assertFalse(any(m.startswith("WARNING") for m in logs.output),
                         "fp32 must never degrade to a warning + bf16")

    def test_dispatched_vae_off_cpu_moves_replacement_to_its_device(self):
        """A dispatched VAE already resident on a device: the rebuild must be placed there."""
        old = _dispatched(_FakeVae(torch.bfloat16))
        # meta device stands in for cuda in a GPU-less test env; the code only checks
        # device.type != "cpu" before calling .to(old_device).
        old.proj = torch.nn.Linear(2, 2, dtype=torch.bfloat16, device="meta")
        replacement = _FakeVae(torch.float32)
        _FakeAutoencoderKLWan.result = replacement
        pipe = types.SimpleNamespace(vae=old)
        self._call(pipe)
        self.assertEqual(len(replacement.to_calls), 1)
        self.assertEqual(replacement.to_calls[0][0][0], torch.device("meta"))

    def test_plain_cpu_load_replaced_without_premature_move(self):
        """te_quantization none (g12.8's regime): rebuilt fp32 VAE stays on CPU for the
        regular downstream device placement, and no hooks are involved."""
        old = _FakeVae(torch.bfloat16)
        replacement = _FakeVae(torch.float32)
        _FakeAutoencoderKLWan.result = replacement
        pipe = types.SimpleNamespace(vae=old)
        with self.assertLogs(level="INFO"):
            self._call(pipe)
        self.assertIs(pipe.vae, replacement)
        self.assertEqual(replacement.to_calls, [])

    def test_rebuild_failure_raises_and_leaves_pipe_untouched(self):
        """Acceptance: non-honorable failure is a loud error exit, never a skip."""
        old = _dispatched(_FakeVae(torch.bfloat16))
        _FakeAutoencoderKLWan.raises = OSError("subfolder vae not found")
        pipe = types.SimpleNamespace(vae=old)
        with self.assertRaises(RuntimeError) as ctx:
            self._call(pipe)
        self.assertIn("cannot be honored", str(ctx.exception))
        self.assertIs(pipe.vae, old)

    def test_bf16_result_is_rejected_not_silently_accepted(self):
        """If from_pretrained hands back a non-fp32 module, that is an error — not the
        old 'leaving bf16' degradation the flag used to allow."""
        _FakeAutoencoderKLWan.result = _FakeVae(torch.bfloat16)
        pipe = types.SimpleNamespace(vae=_dispatched(_FakeVae(torch.bfloat16)))
        with self.assertRaises(RuntimeError) as ctx:
            self._call(pipe)
        self.assertIn("not float32", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
