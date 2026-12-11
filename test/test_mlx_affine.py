"""
Unit tests for model/mlx_affine.py (bd EveryDream2trainer-15r).

CPU-only, zero downloads. The real-world byte order was verified against
mzbac/Z-Image-Turbo-8bit shards vs the Tongyi-MAI/Z-Image-Turbo dense
reference on 2026-12-11 (little-endian packing, UNSIGNED uint8 codes,
0.48 % rel L2 — recorded on bd 8pz); the synthetic quantize→dequant
round-trip here pins the same semantics against regression.
"""
import os
import struct
import tempfile
import unittest

import torch
from safetensors.torch import safe_open, save_file

from model.mlx_affine import (
    dequant_affine,
    load_prequant_safetensors_dir,
    unpack_u32_to_uint8,
)


def mlx_affine_quantize(w: torch.Tensor, group_size: int = 32):
    """Reference MLX-affine quantizer (unsigned codes, biases = group min):
    q = round((w − min) / scale), scale = (max − min) / 255. Returns
    (uint8 codes, scales, biases) with per-input-group granularity."""
    out, length = w.shape
    groups = (length + group_size - 1) // group_size
    q = torch.zeros(out, length, dtype=torch.uint8)
    scales = torch.zeros(out, groups, dtype=torch.float32)
    biases = torch.zeros(out, groups, dtype=torch.float32)
    for g in range(groups):
        sl = slice(g * group_size, min((g + 1) * group_size, length))
        col = w[:, sl].float()
        lo = col.min(dim=1, keepdim=True).values
        hi = col.max(dim=1, keepdim=True).values
        scale = (hi - lo) / 255.0
        codes = ((col - lo) / scale.clamp(min=1e-12)).round().clamp(0, 255)
        scales[:, g] = scale.squeeze(1)
        biases[:, g] = lo.squeeze(1)
        q[:, sl] = codes.to(torch.uint8)
    return q, scales, biases


def pack_uint8_to_u32(q: torch.Tensor) -> torch.Tensor:
    """Pack [out, in] uint8 codes into an int32-viewed uint32 tensor along
    dim 1, little-endian — exactly what MLX writes as a U32 safetensors."""
    out, length = q.shape
    assert length % 4 == 0
    b = q.reshape(out, length // 4, 4).to(torch.int64)
    words = b[..., 0] | (b[..., 1] << 8) | (b[..., 2] << 16) | (b[..., 3] << 24)
    return words.to(torch.int32)  # bit-truncating cast wraps like a uint32 view


class TestUnpackU32(unittest.TestCase):
    def test_roundtrip_is_little_endian(self):
        # One word with distinct bytes: struct LE defines the file order.
        q = torch.tensor([[1, 2, 3, 4, 250, 251, 252, 253]], dtype=torch.uint8)
        packed = pack_uint8_to_u32(q)
        self.assertEqual(packed[0, 0].item() & 0xFFFFFFFF,
                         struct.unpack("<I", bytes([1, 2, 3, 4]))[0])
        self.assertTrue(torch.equal(unpack_u32_to_uint8(packed), q))

    def test_shape_and_rejects(self):
        packed = pack_uint8_to_u32(torch.arange(2 * 8, dtype=torch.uint8).reshape(2, 8))
        self.assertEqual(tuple(unpack_u32_to_uint8(packed).shape), (2, 8))
        with self.assertRaises(ValueError):
            unpack_u32_to_uint8(torch.zeros(4, dtype=torch.int32))          # not 2-D
        with self.assertRaises(ValueError):
            unpack_u32_to_uint8(torch.zeros(2, 2, dtype=torch.float32))     # not packed dtype

    def test_real_shard_geometry(self):
        # mzbac layers.0.attention.to_k: codes [3840, 3840] pack to U32
        # [3840, 960] — assert unpack restores the Linear weight shape.
        packed = pack_uint8_to_u32(torch.zeros(64, 3840, dtype=torch.uint8))
        self.assertEqual(tuple(packed.shape), (64, 960))
        self.assertEqual(tuple(unpack_u32_to_uint8(packed).shape), (64, 3840))

    def test_uint32_input_matches_the_int32_view(self):
        """Same bytes, same codes: the uint32 a modern torch reads out of a U32
        shard must unpack identically to the int32 an older one reads."""
        if not hasattr(torch, "uint32"):
            self.skipTest("this torch build has no uint32 dtype")
        q = torch.tensor([[1, 2, 3, 4, 250, 251, 252, 253]], dtype=torch.uint8)
        packed = pack_uint8_to_u32(q)
        self.assertTrue(torch.equal(unpack_u32_to_uint8(packed.view(torch.uint32)), q))


class TestDequantAffine(unittest.TestCase):
    def test_synthetic_roundtrip(self):
        torch.manual_seed(0)
        w = torch.randn(24, 128) * 0.02
        q, scales, biases = mlx_affine_quantize(w, group_size=32)
        deq = dequant_affine(q, scales, biases, out_dtype=torch.float32)
        rel = (deq - w).norm() / w.norm()
        self.assertLess(rel.item(), 0.02)  # int8/32 round-trip error band

    def test_exact_formula(self):
        q = torch.tensor([[0, 128, 255]], dtype=torch.uint8)
        scales = torch.tensor([[2.0]])
        biases = torch.tensor([[-1.0]])
        deq = dequant_affine(q, scales, biases, out_dtype=torch.float32)
        self.assertTrue(torch.equal(deq, torch.tensor([[-1.0, 255.0, 509.0]])))

    def test_inferred_group_size_from_scales(self):
        q = torch.ones(3, 128, dtype=torch.uint8)
        scales = torch.full((3, 4), 2.0)   # -> group size 32, NOT 128//4 ambiguity
        biases = torch.ones(3, 4)
        deq = dequant_affine(q, scales, biases, out_dtype=torch.float32)
        self.assertTrue(torch.equal(deq, torch.full((3, 128), 3.0)))

    def test_short_last_group(self):
        # in=70 with group_size=32 -> 3 groups, last covers only 6 elements.
        torch.manual_seed(1)
        w = torch.randn(5, 70)
        q, scales, biases = mlx_affine_quantize(w, group_size=32)
        deq = dequant_affine(q, scales, biases, group_size=32, out_dtype=torch.float32)
        self.assertLess(((deq - w).norm() / w.norm()).item(), 0.02)

    def test_bfloat16_output(self):
        q = torch.ones(2, 4, dtype=torch.uint8)
        deq = dequant_affine(q, torch.ones(2, 1), torch.zeros(2, 1))
        self.assertEqual(deq.dtype, torch.bfloat16)

    def test_rejects(self):
        q = torch.ones(2, 8, dtype=torch.uint8)
        with self.assertRaises(ValueError):
            dequant_affine(q.unsqueeze(0), torch.ones(2, 1), torch.ones(2, 1))  # not 2-D
        with self.assertRaises(ValueError):
            dequant_affine(q, torch.ones(2, 2), torch.ones(2, 3))               # s/b mismatch
        with self.assertRaises(ValueError):
            dequant_affine(q, torch.ones(3, 2), torch.ones(3, 2))               # rows != out
        with self.assertRaises(ValueError):
            dequant_affine(q, torch.ones(2, 1), torch.ones(2, 1), group_size=4)  # can't cover


class TestLoadPrequantDir(unittest.TestCase):
    def _write_repo(self, d, split_triple=False):
        torch.manual_seed(2)
        q = (torch.rand(8, 64) * 255).to(torch.uint8)
        scales = torch.rand(8, 2) + 0.5
        biases = torch.randn(8, 2) * 0.1 - 0.5
        dense_expected = (q.float() * scales.repeat_interleave(32, dim=1)
                          + biases.repeat_interleave(32, dim=1))
        triple = {
            "layers.0.attention.to_k.weight": pack_uint8_to_u32(q),
            "layers.0.attention.to_k.scales": scales,
            "layers.0.attention.to_k.biases": biases,
        }
        plain = {
            "layers.0.norm.weight": torch.rand(64),
            "layers.0.proj.bias": torch.randn(8),
        }
        if split_triple:  # scales/biases in another shard than the weight
            save_file({k: v for k, v in triple.items() if k.endswith(".weight")},
                      os.path.join(d, "model-1.safetensors"))
            save_file({**{k: v for k, v in triple.items() if not k.endswith(".weight")},
                       **plain}, os.path.join(d, "model-2.safetensors"))
        else:
            save_file({**triple, **plain}, os.path.join(d, "model-1.safetensors"))
        return q, dense_expected, plain

    def test_classifies_dequants_and_drops_pseudo_keys(self):
        with tempfile.TemporaryDirectory() as d:
            q, dense_expected, plain = self._write_repo(d)
            state = load_prequant_safetensors_dir(d, out_dtype=torch.float32)
            self.assertNotIn("layers.0.attention.to_k.scales", state)
            self.assertNotIn("layers.0.attention.to_k.biases", state)
            self.assertEqual(tuple(state["layers.0.attention.to_k.weight"].shape), (8, 64))
            self.assertTrue(torch.allclose(
                state["layers.0.attention.to_k.weight"], dense_expected, atol=1e-6))
            for key, tensor in plain.items():
                self.assertTrue(torch.equal(state[key], tensor))

    def test_triple_split_across_shards(self):
        with tempfile.TemporaryDirectory() as d:
            _, dense_expected, _ = self._write_repo(d, split_triple=True)
            state = load_prequant_safetensors_dir(d, out_dtype=torch.float32)
            self.assertTrue(torch.allclose(
                state["layers.0.attention.to_k.weight"], dense_expected, atol=1e-6))

    def test_empty_dir_raises(self):
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(FileNotFoundError):
                load_prequant_safetensors_dir(d)

    def test_u32_stored_weight_loads(self):
        """The repo format stores the packing as U32, and modern torch hands that
        back as a native ``uint32`` tensor (older torch gives ``int32``). Fixtures
        that only ever write int32 cannot see the difference — the first real box
        run died on it (bd EveryDream2trainer-1qe), so this one goes through
        ``save_file`` to get a genuine U32 header.
        """
        if not hasattr(torch, "uint32"):
            self.skipTest("this torch build has no uint32 dtype")
        torch.manual_seed(3)
        w = torch.randn(8, 64) * 0.02
        q, scales, biases = mlx_affine_quantize(w, group_size=32)
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "model-00001-of-00002.safetensors")
            save_file({"layers.0.attention.to_k.weight": pack_uint8_to_u32(q).view(torch.uint32),
                       "layers.0.attention.to_k.scales": scales,
                       "layers.0.attention.to_k.biases": biases}, path)
            with safe_open(path, framework="pt") as f:
                self.assertEqual(f.get_slice("layers.0.attention.to_k.weight").get_dtype(), "U32")
            state = load_prequant_safetensors_dir(d, out_dtype=torch.float32)
            deq = state["layers.0.attention.to_k.weight"]
            self.assertEqual(tuple(deq.shape), (8, 64))
            self.assertLess(((deq - w).norm() / w.norm()).item(), 0.02)


if __name__ == "__main__":
    unittest.main()
