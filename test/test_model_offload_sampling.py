"""CPU-offloaded helpers must be resident for a sampling pass (bd EveryDream2trainer-1qe).

``--offload_vae`` / ``--offload_text_encoder`` keep those components on CPU between
training steps, and the modern sample path cannot bulk ``pipe.to(device)`` the
pipeline (quantized and accelerate-dispatched components reject ``.to()``). Without
staging, the pipeline convolves device-resident latents against CPU weights — the
"Input type (CUDABFloat16Type) and weight type (CPUBFloat16Type)" that killed the
first pre-quantized Z-Image sample round.

The device *move* needs real cross-device hardware, so what is pinned here is the
decision that drives it: which components get staged, which are left alone, and
that the staging is undone on exit.
"""
import os
import sys
import types
import unittest

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from utils.model_offload import (aux_staged_for_sampling,  # noqa: E402
                                 _stageable_components)

CUDA = torch.device("cuda")


def _model(**components) -> types.SimpleNamespace:
    defaults = dict(vae=None, text_encoder=None, text_encoder_2=None)
    defaults.update(components)
    return types.SimpleNamespace(**defaults)


class TestStageableComponents(unittest.TestCase):
    def test_offloaded_vae_is_selected_for_cuda(self):
        vae = torch.nn.Linear(2, 2)          # CPU-resident, as --offload_vae leaves it
        picked = list(_stageable_components(_model(vae=vae), CUDA))
        self.assertEqual([attr for attr, _c, _d in picked], ["vae"])
        self.assertEqual(picked[0][1], vae)
        self.assertEqual(picked[0][2].type, "cpu")

    def test_all_three_helpers_are_covered(self):
        model = _model(vae=torch.nn.Linear(2, 2),
                       text_encoder=torch.nn.Linear(2, 2),
                       text_encoder_2=torch.nn.Linear(2, 2))
        self.assertEqual([attr for attr, _c, _d in _stageable_components(model, CUDA)],
                         ["vae", "text_encoder", "text_encoder_2"])

    def test_component_already_on_target_is_skipped(self):
        model = _model(vae=torch.nn.Linear(2, 2))
        self.assertEqual(list(_stageable_components(model, torch.device("cpu"))), [])

    def test_dispatched_component_is_skipped(self):
        """An accelerate/BnB-dispatched module raises on .to(); its hooks already
        bring weights in per forward, so touching it would both crash and be wrong."""
        te = torch.nn.Linear(2, 2)
        te._hf_hook = object()
        self.assertEqual(list(_stageable_components(_model(text_encoder=te), CUDA)), [])

    def test_missing_and_parameterless_components_are_skipped(self):
        self.assertEqual(list(_stageable_components(_model(), CUDA)), [])
        empty = _model(vae=torch.nn.Sequential())    # no parameters at all
        self.assertEqual(list(_stageable_components(empty, CUDA)), [])

    def test_backbone_is_never_a_staging_candidate(self):
        """Sampling must not relocate a 6B quantized transformer as a side effect of
        writing a preview image — that is the driver's job, not the sampler's."""
        model = _model(vae=torch.nn.Linear(2, 2))
        model.backbone = torch.nn.Linear(2, 2)
        model.transformer = torch.nn.Linear(2, 2)
        attrs = [attr for attr, _c, _d in _stageable_components(model, CUDA)]
        self.assertEqual(attrs, ["vae"])


class TestStagingIsReverted(unittest.TestCase):
    def test_components_return_to_their_original_device(self):
        """The only observable half on a CPU-only host: a same-target stage must be a
        no-op that still yields an empty restore list, so --offload_vae keeps holding."""
        vae = torch.nn.Linear(2, 2)
        before = next(vae.parameters()).device
        with aux_staged_for_sampling(_model(vae=vae), "cpu") as staged:
            self.assertEqual(staged, [])
            self.assertEqual(next(vae.parameters()).device, before)
        self.assertEqual(next(vae.parameters()).device, before)

    def test_restored_components_are_movable_afterwards(self):
        vae = torch.nn.Linear(2, 2)
        with aux_staged_for_sampling(_model(vae=vae), "cpu"):
            pass
        vae.to("cpu")                        # no half-applied state left behind
        self.assertEqual(next(vae.parameters()).device.type, "cpu")


if __name__ == "__main__":
    unittest.main()
