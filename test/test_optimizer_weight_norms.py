"""Weight-norm logging must survive quantized backbones (bd EveryDream2trainer-1qe).

``EveryDreamOptimizer`` logs ``optimizer/unet_weight_norm`` for every backbone
parameter. Under QLoRA the backbone weights are not plain tensors: a torchao
``Int8Tensor`` raises ``NotImplementedError`` on ``aten.linalg_vector_norm`` (the
first pre-quantized Z-Image training step died here), and a bitsandbytes weight
is packed codes whose stored norm is a meaningless finite number.

Both are skipped: a QLoRA backbone is frozen, so its weight norm is a constant,
while the LoRA deltas and gradients that actually train are plain tensors.
"""
import os
import sys
import unittest

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from optimizer.optimizers import EveryDreamOptimizer, _is_opaque_weight  # noqa: E402


class _SubclassedTensor(torch.Tensor):
    """Stand-in for a torchao tensor subclass (Int8Tensor/Float8Tensor): a real
    Tensor whose type is not torch.Tensor, which is what the guard keys on. No
    torchao import, so this runs on any machine."""


class _Stub:
    """Just enough EveryDreamOptimizer to exercise _get_norm."""

    _calculate_norm = EveryDreamOptimizer._calculate_norm

    def __init__(self):
        self.noticed = False

    def _note_opaque_weights(self):
        self.noticed = True


def _opaque_tensor(values):
    base = torch.tensor(values, dtype=torch.float32)
    return base.as_subclass(_SubclassedTensor)


class TestIsOpaqueWeight(unittest.TestCase):
    def test_plain_tensor_is_measurable(self):
        self.assertFalse(_is_opaque_weight(torch.nn.Parameter(torch.zeros(4))))

    def test_tensor_subclass_is_opaque(self):
        self.assertTrue(_is_opaque_weight(_opaque_tensor([1.0, 2.0])))

    def test_bitsandbytes_packed_param_is_opaque(self):
        # A float tensor on purpose: nn.Parameter rejects integer dtypes, and the
        # clause under test is the quant_state marker bnb attaches, not the dtype.
        param = torch.nn.Parameter(torch.zeros(4))
        param.quant_state = object()          # what bnb attaches to a quantized weight
        self.assertTrue(_is_opaque_weight(param))


class TestGetNormSkipsOpaqueWeights(unittest.TestCase):
    def test_norm_of_the_trainable_params_is_still_reported(self):
        loras = [torch.nn.Parameter(torch.tensor([3.0, 4.0]))]   # norm 5
        quantized = [_opaque_tensor([1.0, 2.0])]
        stub = _Stub()
        norm = EveryDreamOptimizer._get_norm(stub, loras + quantized, lambda p: p.data)
        self.assertAlmostEqual(norm, 5.0, places=5)
        self.assertTrue(stub.noticed, msg="skipping quantized weights must be announced")

    def test_plain_parameters_do_not_trigger_the_notice(self):
        stub = _Stub()
        params = [torch.nn.Parameter(torch.tensor([3.0, 4.0]))]
        self.assertAlmostEqual(
            EveryDreamOptimizer._get_norm(stub, params, lambda p: p.data), 5.0, places=5)
        self.assertFalse(stub.noticed)

    def test_all_quantized_group_logs_zero_not_crash(self):
        """A QLoRA run's weight-norm curve becomes 0.0 rather than raising: the
        tensorboard tag exists, the frozen base simply has nothing to report."""
        stub = _Stub()
        self.assertEqual(
            EveryDreamOptimizer._get_norm(stub, [_opaque_tensor([1.0, 2.0])], lambda p: p.data),
            0.0)


if __name__ == "__main__":
    unittest.main()
