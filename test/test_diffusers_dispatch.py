"""
Zero-download CPU unit tests for the s6t.3 spec-driven dispatch modules:
core/conditioning.py, core/latents.py, core/loss_diffusers.py, and the
core/loss_sana.py delegation parity.

Everything runs against tiny synthetic models/tokenizers/VAEs — no HF
downloads, no GPU.
"""
import json
import os
import tempfile
import types
import unittest

import torch
import torch.nn as nn

from core.conditioning import (
    ConditioningBatch,
    _CONDITIONING_ENCODER_FNS,
    encode_conditioning,
    encode_null_conditioning,
)
from core.latents import _LATENT_NORMALIZER_FNS, encode_latents
from core.loss_diffusers import (
    _FORWARD_ADAPTER_FNS,
    compute_diffusers_dpo_loss,
    compute_diffusers_loss,
)
from core.loss_sana import compute_sana_dpo_loss, compute_sana_loss
from model.bases import TRAIN_BASE_SPECS, TrainBaseSpec, TrainCapabilities, spec_for
from utils import stage_dump


def _spec(**overrides):
    """A sana-derived spec with field overrides (frozen dataclasses → replace)."""
    import dataclasses
    base = TRAIN_BASE_SPECS["sana"]
    return dataclasses.replace(base, **overrides)


class FakeVAEDist:
    def __init__(self, mode_tensor, sample_tensor):
        self._mode = mode_tensor
        self._sample = sample_tensor

    def mode(self):
        return self._mode

    def sample(self):
        return self._sample


class FakeDCOutput:
    """AutoencoderDC-style encode output: exposes .latent directly."""
    def __init__(self, latent):
        self.latent = latent


class FakeKLOutput:
    """AutoencoderKL-style encode output: exposes .latent_dist only."""
    def __init__(self, dist):
        self.latent_dist = dist


class FakeVAE(nn.Module):
    def __init__(self, config, output_factory):
        super().__init__()
        self.config = config
        self.dummy = nn.Parameter(torch.zeros(1))
        self._output_factory = output_factory
        self.encoded_dtype = None

    def encode(self, images):
        self.encoded_dtype = images.dtype
        return self._output_factory(images)


class FakeConfig:
    def __init__(self, **kw):
        self.__dict__.update(kw)


class FakeModel:
    """Minimal stand-in for DiffusersTrainingModel: spec + placement slots."""
    def __init__(self, spec, vae, dtype=torch.float32):
        self.spec = spec
        self.vae = vae
        self.dtype = dtype

    @property
    def is_video(self):
        return self.spec.is_video


# ---------------------------------------------------------------------------
# Latent normalizers + encode_latents
# ---------------------------------------------------------------------------

class TestLatentDispatch(unittest.TestCase):
    def setUp(self):
        self.device = torch.device("cpu")
        self.wan_spec = TRAIN_BASE_SPECS["sana-video"]
        self.image_spec = TRAIN_BASE_SPECS["sana"]

    def _wan_model(self, latent):
        # Wan VAE: z_dim=16 with 16-entry per-channel stats
        cfg = FakeConfig(z_dim=16,
                         latents_mean=[0.5 * (i % 3 - 1) for i in range(16)],
                         latents_std=[1.0 + 0.1 * (i % 4) for i in range(16)])
        vae = FakeVAE(cfg, lambda imgs: FakeKLOutput(FakeVAEDist(mode_tensor=latent,
                                                                 sample_tensor=latent + 100.0)))
        return FakeModel(self.wan_spec, vae)

    def test_all_normalizer_kinds_registered(self):
        self.assertEqual(set(_LATENT_NORMALIZER_FNS),
                         {"scaling_factor", "shift_scale", "wan_channel_norm",
                          "qwen_channel_norm", "none"})

    def test_scaling_factor_matches_train_sana_order(self):
        raw = torch.randn(2, 32, 4, 4)
        vae = FakeVAE(FakeConfig(scaling_factor=0.42), lambda imgs: FakeDCOutput(raw))
        model = FakeModel(self.image_spec, vae)
        out = encode_latents(model, torch.zeros(2, 3, 8, 8), self.device)
        # cast-then-scale, matching train_sana.py's image branch exactly
        self.assertTrue(torch.equal(out, raw.to(model.dtype) * 0.42))

    def test_shift_scale(self):
        raw = torch.randn(1, 16, 3, 3)
        vae = FakeVAE(FakeConfig(scaling_factor=2.0, shift_factor=0.25),
                      lambda imgs: FakeKLOutput(FakeVAEDist(raw, raw)))
        model = FakeModel(_spec(latent_norm_kind="shift_scale"), vae)
        out = encode_latents(model, torch.zeros(1, 3, 8, 8), self.device)
        self.assertTrue(torch.allclose(out, (raw - 0.25) * 2.0))

    def test_shift_scale_defaults_missing_shift_factor_to_zero(self):
        raw = torch.randn(1, 16, 3, 3)
        vae = FakeVAE(FakeConfig(scaling_factor=1.5),
                      lambda imgs: FakeKLOutput(FakeVAEDist(raw, raw)))
        model = FakeModel(_spec(latent_norm_kind="shift_scale"), vae)
        out = encode_latents(model, torch.zeros(1, 3, 8, 8), self.device)
        self.assertTrue(torch.allclose(out, raw * 1.5))

    def test_wan_channel_norm_ported_math(self):
        latent = torch.randn(1, 16, 1, 4, 4)
        model = self._wan_model(latent)
        out = encode_latents(model, torch.zeros(1, 3, 1, 8, 8), self.device)
        # spec default is posterior 'mode' (s78 video parity)
        z_dim = model.vae.config.z_dim
        mean = torch.tensor(model.vae.config.latents_mean, dtype=torch.float32).view(1, z_dim, 1, 1, 1)
        std = torch.tensor(model.vae.config.latents_std, dtype=torch.float32).view(1, z_dim, 1, 1, 1)
        self.assertTrue(torch.equal(out, (latent - mean) / std))

    def test_none_override_is_identity_cast(self):
        latent = torch.randn(1, 16, 1, 4, 4)
        model = self._wan_model(latent)
        out = encode_latents(model, torch.zeros(1, 3, 1, 8, 8), self.device,
                             latent_norm_override="none")
        self.assertTrue(torch.equal(out, latent.to(model.dtype)))

    def test_latent_sample_override_selects_posterior_sample(self):
        latent = torch.randn(1, 16, 1, 4, 4)
        model = self._wan_model(latent)
        out = encode_latents(model, torch.zeros(1, 3, 1, 8, 8), self.device,
                             latent_norm_override="none",
                             latent_sample_override="sample")
        self.assertTrue(torch.equal(out, (latent + 100.0).to(model.dtype)))

    def test_unknown_norm_kind_raises_keyerror(self):
        latent = torch.randn(1, 16, 1, 4, 4)
        model = self._wan_model(latent)
        with self.assertRaises(KeyError):
            encode_latents(model, torch.zeros(1, 3, 1, 8, 8), self.device,
                           latent_norm_override="bogus")

    def test_stage_dump_hooks_preserved(self):
        with tempfile.TemporaryDirectory() as d:
            stage_dump.set_dump_dir(d)
            try:
                latent = torch.randn(1, 16, 1, 4, 4)
                model = self._wan_model(latent)
                encode_latents(model, torch.zeros(1, 3, 1, 8, 8), self.device)
                files = sorted(os.listdir(d))
                self.assertIn("03_vae_encode_raw_0000.pt", files)
                self.assertIn("04_latents_scaled_0000.pt", files)
                with open(os.path.join(d, "04_latents_scaled_0000.json")) as f:
                    sidecar = json.load(f)
                # harness-visible extras preserved on the video branch
                self.assertEqual(sidecar["extra"]["video_latent_norm"], "wan_channel_norm")
                self.assertEqual(sidecar["extra"]["latent_sample"], "mode")
                with open(os.path.join(d, "03_vae_encode_raw_0000.json")) as f:
                    sidecar = json.load(f)
                self.assertTrue(sidecar["extra"]["is_video"])
            finally:
                stage_dump.set_dump_dir(None)

    def test_slice_size_matches_full_batch(self):
        w = torch.randn(32, 4, 4)
        vae = FakeVAE(FakeConfig(scaling_factor=0.5),
                      lambda imgs: FakeDCOutput(w.unsqueeze(0).expand(imgs.shape[0], -1, -1, -1)))
        model = FakeModel(self.image_spec, vae)
        images = torch.zeros(3, 3, 8, 8)
        full = encode_latents(model, images, self.device)
        sliced = encode_latents(model, images, self.device, slice_size=1)
        self.assertTrue(torch.equal(full, sliced))


# ---------------------------------------------------------------------------
# ConditioningBatch helpers
# ---------------------------------------------------------------------------

class TestConditioningBatch(unittest.TestCase):
    def test_tensor_dict_roundtrip_full(self):
        cond = ConditioningBatch(
            embeds=torch.randn(2, 5, 3),
            mask=torch.ones(2, 5, dtype=torch.long),
            pooled_embeds=torch.randn(2, 3),
            extras={"text_ids": torch.zeros(2, 5, 2)},
        )
        tensors = cond.to_tensor_dict()
        self.assertEqual(set(tensors),
                         {"embeds", "mask", "pooled_embeds", "extra.text_ids"})
        restored = ConditioningBatch.from_tensor_dict(tensors)
        self.assertTrue(torch.equal(restored.embeds, cond.embeds))
        self.assertTrue(torch.equal(restored.mask, cond.mask))
        self.assertTrue(torch.equal(restored.pooled_embeds, cond.pooled_embeds))
        self.assertTrue(torch.equal(restored.extras["text_ids"], cond.extras["text_ids"]))

    def test_tensor_dict_roundtrip_embeds_only(self):
        cond = ConditioningBatch(embeds=torch.randn(1, 4, 2))
        tensors = cond.to_tensor_dict()
        self.assertEqual(set(tensors), {"embeds"})
        restored = ConditioningBatch.from_tensor_dict(tensors)
        self.assertIsNone(restored.mask)
        self.assertIsNone(restored.pooled_embeds)
        self.assertEqual(restored.extras, {})
        with self.assertRaises(KeyError):
            ConditioningBatch.from_tensor_dict({"mask": torch.ones(1, 1)})

    def test_slice(self):
        cond = ConditioningBatch(
            embeds=torch.arange(3 * 2 * 1, dtype=torch.float32).view(3, 2, 1),
            mask=torch.ones(3, 2, dtype=torch.long),
            pooled_embeds=torch.arange(3, dtype=torch.float32).view(3, 1),
            extras={"x": torch.arange(3, dtype=torch.float32).view(3, 1)},
        )
        part = cond.slice(slice(1, 3))
        self.assertEqual(tuple(part.embeds.shape), (2, 2, 1))
        self.assertTrue(torch.equal(part.pooled_embeds, cond.pooled_embeds[1:3]))
        self.assertTrue(torch.equal(part.extras["x"], cond.extras["x"][1:3]))
        idx = torch.tensor([2, 0])
        gathered = cond.slice(idx)
        self.assertTrue(torch.equal(gathered.embeds, cond.embeds[idx]))
        self.assertIsNone(ConditioningBatch(embeds=cond.embeds).slice(slice(0, 2)).mask)

    def test_to_device_dtype_mask_not_cast(self):
        cond = ConditioningBatch(embeds=torch.ones(1, 2, 2),
                                 mask=torch.ones(1, 2, dtype=torch.long))
        moved = cond.to(torch.device("cpu"), torch.bfloat16)
        self.assertEqual(moved.embeds.dtype, torch.bfloat16)
        self.assertEqual(moved.mask.dtype, torch.long)

    def test_trim_and_pad_batch(self):
        def item(actual_len, padded_to, value):
            embeds = torch.full((1, padded_to, 2), float(value))
            mask = torch.zeros(1, padded_to, dtype=torch.long)
            embeds[:, :actual_len] = float(value)
            mask[:, :actual_len] = 1
            # zero out padded rows so trim+pad round is exact
            embeds[:, actual_len:] = 0.0
            return ConditioningBatch(embeds=embeds, mask=mask)

        merged = ConditioningBatch.trim_and_pad_batch([item(3, 10, 1.0), item(5, 8, 2.0)])
        # trimmed to actual lengths, padded to the batch max (5)
        self.assertEqual(tuple(merged.embeds.shape), (2, 5, 2))
        self.assertEqual(merged.mask.shape, (2, 5))
        self.assertTrue(torch.equal(merged.mask[0], torch.tensor([1, 1, 1, 0, 0])))
        self.assertTrue(torch.equal(merged.mask[1], torch.tensor([1, 1, 1, 1, 1])))
        self.assertTrue(torch.all(merged.embeds[0, :3] == 1.0))
        self.assertTrue(torch.all(merged.embeds[1] == 2.0))

    def test_apply_cond_dropout(self):
        cond = ConditioningBatch(embeds=torch.ones(3, 6, 2),
                                 mask=torch.ones(3, 6, dtype=torch.long))
        null = ConditioningBatch(embeds=torch.zeros(1, 4, 2),
                                 mask=torch.zeros(1, 4, dtype=torch.long))
        cd = torch.tensor([True, False, True])
        out = cond.apply_cond_dropout(cd, null)
        self.assertIs(out, cond)
        self.assertTrue(torch.all(cond.embeds[0] == 0.0))   # null, padded to N=6
        self.assertTrue(torch.all(cond.embeds[1] == 1.0))   # untouched
        self.assertTrue(torch.all(cond.embeds[2] == 0.0))
        self.assertTrue(torch.equal(cond.mask[0], torch.tensor([0., 0., 0., 0., 0., 0.]).long()))
        # rows past the null's own length stay mask=0 → padded region masked out
        self.assertTrue(torch.all(cond.mask[0, 4:] == 0))

    def test_apply_cond_dropout_none_selected_is_noop(self):
        cond = ConditioningBatch(embeds=torch.ones(2, 3, 2))
        before = cond.embeds.clone()
        cond.apply_cond_dropout(torch.tensor([False, False]),
                                ConditioningBatch(embeds=torch.zeros(1, 3, 2)))
        self.assertTrue(torch.equal(cond.embeds, before))


# ---------------------------------------------------------------------------
# Conditioning encoders
# ---------------------------------------------------------------------------

class FakeGemmaTokenizer:
    """Records the exact texts it was asked to encode."""
    def __init__(self):
        self.padding_side = "right"
        self.recorded = []

    def encode(self, text):
        return [0] * max(1, len(text))

    def __call__(self, texts, *, padding, max_length, truncation,
                 add_special_tokens, return_tensors):
        assert truncation and add_special_tokens
        assert return_tensors == "pt"
        self.recorded = list(texts)
        ids = [[1 + (ord(c) % 7) for c in t] for t in texts]
        n = max(len(row) for row in ids)
        input_ids = torch.tensor([row + [0] * (n - len(row)) for row in ids])
        attention_mask = torch.tensor([[1] * len(row) + [0] * (n - len(row)) for row in ids])
        return types.SimpleNamespace(input_ids=input_ids, attention_mask=attention_mask)


class TinyTextEncoder(nn.Module):
    def forward(self, input_ids, attention_mask=None):
        return (input_ids.unsqueeze(-1).expand(-1, -1, 4).float(),)


class FakeCondModel:
    def __init__(self, spec, **kw):
        self.spec = spec
        self.dtype = torch.float32
        self.max_sequence_length = 300
        self.complex_human_instruction = []
        self.tokenizer = FakeGemmaTokenizer()
        self.text_encoder = TinyTextEncoder()
        self.build_pipeline_calls = 0
        self.__dict__.update(kw)

    def build_inference_pipeline(self, scheduler=None):
        self.build_pipeline_calls += 1
        return self.pipe


class TestConditioningDispatch(unittest.TestCase):
    def setUp(self):
        self.device = torch.device("cpu")

    def test_table_keys(self):
        self.assertEqual(set(_CONDITIONING_ENCODER_FNS),
                         {"gemma_chi", "pipeline_encode_prompt", "zimage"})

    def test_gemma_chi_preserves_lowercase_and_chi(self):
        model = FakeCondModel(TRAIN_BASE_SPECS["sana"])
        model.complex_human_instruction = ["You are a helpful assistant."]
        cond = encode_conditioning(model, ["Photo of a CAT", "dog"], self.device)
        # complex_human_instruction + lowercase behavior preserved verbatim
        chi = "you are a helpful assistant."
        self.assertTrue(all(t.startswith(chi) for t in model.tokenizer.recorded))
        self.assertTrue(all(t == t.lower() for t in model.tokenizer.recorded))
        self.assertEqual(cond.embeds.shape[0], 2)
        self.assertEqual(cond.embeds.shape[2], 4)  # TinyTextEncoder width
        self.assertEqual(tuple(cond.mask.shape), tuple(cond.embeds.shape[:2]))
        # masks are the tokenizer's 1/0 keep-pad pattern
        for row in cond.mask.tolist():
            self.assertEqual(row, [1] * sum(row) + [0] * (len(row) - sum(row)))

    def test_gemma_chi_slice_size(self):
        model = FakeCondModel(TRAIN_BASE_SPECS["sana"])
        full = encode_conditioning(model, ["alpha", "beta gamma"], self.device)
        sliced = encode_conditioning(model, ["alpha", "beta gamma"], self.device, slice_size=1)
        # sliced outputs are padded to the global max N before concat
        self.assertEqual(sliced.embeds.shape, full.embeds.shape)
        self.assertTrue(torch.equal(sliced.embeds, full.embeds))
        self.assertTrue(torch.equal(sliced.mask, full.mask))

    def test_null_conditioning_uses_empty_caption(self):
        model = FakeCondModel(TRAIN_BASE_SPECS["sana"])
        cond = encode_null_conditioning(model, self.device)
        self.assertEqual(cond.embeds.shape[0], 1)
        self.assertEqual(len(model.tokenizer.recorded), 1)

    def test_pipeline_encode_prompt_uses_zero_copy_pipeline(self):
        embeds = torch.randn(2, 5, 8)
        pooled = torch.randn(2, 8)

        class Pipe:
            def encode_prompt(self, prompts, device=None, max_sequence_length=None):
                assert len(prompts) == 2 and max_sequence_length == 300
                return embeds, torch.zeros(2, 5, 2), pooled  # 3D second → text_ids, not mask

        model = FakeCondModel(_spec(conditioning_kind="pipeline_encode_prompt",
                                    forward_adapter="generic_transformer"))
        model.pipe = Pipe()
        cond = encode_conditioning(model, ["a", "b"], self.device)
        self.assertEqual(model.build_pipeline_calls, 1)  # no from_pretrained rebuild
        self.assertTrue(torch.equal(cond.embeds, embeds))
        self.assertIsNone(cond.mask)
        self.assertTrue(torch.equal(cond.pooled_embeds, pooled))

    def test_pipeline_encode_prompt_dict_output(self):
        out = {"prompt_embeds": torch.randn(1, 4, 6),
               "prompt_attention_mask": torch.ones(1, 4, dtype=torch.long),
               "pooled_prompt_embeds": torch.randn(1, 6),
               "text_ids": torch.zeros(1, 4, 2)}

        class Pipe:
            def encode_prompt(self, prompts, device=None, max_sequence_length=None):
                return out

        model = FakeCondModel(_spec(conditioning_kind="pipeline_encode_prompt"))
        model.pipe = Pipe()
        cond = encode_conditioning(model, ["x"], self.device)
        self.assertTrue(torch.equal(cond.embeds, out["prompt_embeds"]))
        self.assertTrue(torch.equal(cond.mask, out["prompt_attention_mask"]))
        self.assertTrue(torch.equal(cond.pooled_embeds, out["pooled_prompt_embeds"]))
        self.assertTrue(torch.equal(cond.extras["text_ids"], out["text_ids"]))

    def test_pipeline_encode_prompt_fallback_without_encode_prompt(self):
        class BarePipe:
            pass

        model = FakeCondModel(_spec(conditioning_kind="pipeline_encode_prompt"))
        model.pipe = BarePipe()
        cond = encode_conditioning(model, ["hello there"], self.device)
        # fell back to tokenizer + text_encoder
        self.assertEqual(tuple(cond.embeds.shape), (1, 11, 4))
        self.assertEqual(tuple(cond.mask.shape), (1, 11))

    def test_unknown_conditioning_kind_raises(self):
        model = FakeCondModel(_spec(conditioning_kind="bogus"))
        with self.assertRaises(KeyError):
            encode_conditioning(model, ["x"], self.device)

    def test_model_without_spec_raises_typeerror(self):
        with self.assertRaises(TypeError):
            encode_conditioning(object(), ["x"], self.device)


# ---------------------------------------------------------------------------
# Loss dispatch + forward adapters
# ---------------------------------------------------------------------------

class FakeScheduler:
    """TrainFlowMatchEulerDiscreteScheduler-shaped add_noise:
    z_t = (1 - t)·z + t·noise."""
    def __init__(self, alphas_cumprod=None):
        if alphas_cumprod is not None:
            self.alphas_cumprod = alphas_cumprod

    def add_noise(self, z, noise, timesteps):
        t = timesteps.view(-1, *([1] * (z.ndim - 1)))
        return z * (1 - t) + noise * t


def make_cond(seed=0, b=2, n=5, c=8):
    g = torch.Generator().manual_seed(seed)
    return ConditioningBatch(
        embeds=torch.randn(b, n, c, generator=g),
        mask=torch.ones(b, n, dtype=torch.long),
    )


class RecordingTransformer(nn.Module):
    """Deterministic fake backbone; records the kwargs it was called with."""
    def __init__(self, output="sample", scale=0.5):
        super().__init__()
        self.calls = []
        self.output = output
        self.scale = scale

    def forward(self, **kwargs):
        self.calls.append(kwargs)
        pred = kwargs["hidden_states"] * self.scale
        if self.output == "sample":
            return types.SimpleNamespace(sample=pred)
        if self.output == "tuple":
            return (pred,)
        return pred


class TestLossDispatch(unittest.TestCase):
    def setUp(self):
        self.spec = TRAIN_BASE_SPECS["sana"]
        torch.manual_seed(7)
        self.z = torch.randn(2, 32, 4, 4)
        self.noise = torch.randn_like(self.z)
        self.timesteps = torch.rand(2) * 1000
        self.cond = make_cond()
        self.scheduler = FakeScheduler()

    def test_table_keys(self):
        self.assertEqual(set(_FORWARD_ADAPTER_FNS),
                         {"sana", "generic_transformer", "zimage", "krea2"})

    def test_sana_adapter_passes_documented_kwargs(self):
        backbone = RecordingTransformer()
        compute_diffusers_loss(backbone, self.scheduler, self.z, self.cond,
                               self.timesteps, spec=self.spec, noise=self.noise)
        kwargs = backbone.calls[0]
        self.assertEqual(set(kwargs),
                         {"hidden_states", "encoder_hidden_states", "timestep",
                          "encoder_attention_mask"})
        self.assertTrue(torch.equal(kwargs["encoder_hidden_states"], self.cond.embeds))
        self.assertTrue(torch.equal(kwargs["encoder_attention_mask"], self.cond.mask))

    def test_generic_transformer_optional_streams(self):
        backbone = RecordingTransformer(output="tuple")
        cond = make_cond()
        cond.pooled_embeds = torch.randn(2, 8)
        spec = _spec(forward_adapter="generic_transformer")
        compute_diffusers_loss(backbone, self.scheduler, self.z, cond, self.timesteps,
                               spec=spec, noise=self.noise)
        kwargs = backbone.calls[0]
        self.assertIn("pooled_projections", kwargs)
        self.assertIn("encoder_attention_mask", kwargs)

        # mask-less / pooled-less conditioning omits both kwargs
        bare = ConditioningBatch(embeds=torch.randn(2, 5, 8))
        backbone.calls.clear()
        compute_diffusers_loss(backbone, self.scheduler, self.z, bare, self.timesteps,
                               spec=spec, noise=self.noise)
        self.assertEqual(set(backbone.calls[0]),
                         {"hidden_states", "encoder_hidden_states", "timestep"})

    def test_flow_velocity_target(self):
        backbone = RecordingTransformer()
        loss, pred, target = compute_diffusers_loss(
            backbone, self.scheduler, self.z, self.cond, self.timesteps,
            spec=self.spec, noise=self.noise)
        self.assertTrue(torch.equal(target, self.noise - self.z))
        self.assertEqual(loss.shape, self.z.shape)
        sig = self.timesteps.view(-1, 1, 1, 1)
        noisy = self.z * (1 - sig) + self.noise * sig
        self.assertTrue(torch.equal(pred, noisy * 0.5))  # fake backbone = hidden*0.5

    def test_epsilon_target(self):
        loss, pred, target = compute_diffusers_loss(
            RecordingTransformer(), self.scheduler, self.z, self.cond, self.timesteps,
            spec=_spec(prediction_target="epsilon"), noise=self.noise)
        self.assertTrue(torch.equal(target, self.noise))

    def test_v_prediction_target(self):
        alphas = torch.linspace(0.99, 0.02, 1000)
        sched = FakeScheduler(alphas_cumprod=alphas)
        spec = _spec(prediction_target="v_prediction")
        loss, pred, target = compute_diffusers_loss(
            RecordingTransformer(), sched, self.z, self.cond, self.timesteps,
            spec=spec, noise=self.noise)
        idx = self.timesteps.round().long().clamp(0, 999)
        abar = alphas[idx].view(-1, 1, 1, 1)
        expected = abar.sqrt() * self.noise - (1 - abar).sqrt() * self.z
        self.assertTrue(torch.allclose(target, expected))

    def test_unknown_forward_adapter_raises(self):
        with self.assertRaises(KeyError):
            compute_diffusers_loss(RecordingTransformer(), self.scheduler, self.z,
                                   self.cond, self.timesteps,
                                   spec=_spec(forward_adapter="bogus"),
                                   noise=self.noise)

    def test_slice_size_matches_full_batch(self):
        full_backbone = RecordingTransformer()
        slice_backbone = RecordingTransformer()
        full = compute_diffusers_loss(full_backbone, self.scheduler, self.z, self.cond,
                                      self.timesteps, spec=self.spec, noise=self.noise)
        sliced = compute_diffusers_loss(slice_backbone, self.scheduler, self.z, self.cond,
                                        self.timesteps, spec=self.spec, noise=self.noise,
                                        slice_size=1)
        for a, b in zip(full, sliced):
            self.assertTrue(torch.equal(a, b))
        # the sliced cond rows must reach the backbone, not the whole batch
        self.assertEqual(tuple(slice_backbone.calls[0]["encoder_hidden_states"].shape),
                         (1, 5, 8))

    def test_5d_video_latents(self):
        z = torch.randn(1, 16, 2, 4, 4)
        cond = make_cond(b=1)
        noise = torch.randn_like(z)
        loss, pred, target = compute_diffusers_loss(
            RecordingTransformer(), FakeScheduler(), z, cond, torch.rand(1) * 1000,
            spec=TRAIN_BASE_SPECS["sana-video"], noise=noise)
        self.assertEqual(loss.shape, z.shape)
        self.assertTrue(torch.equal(target, noise - z))

    def test_dpo_output_shapes_and_keys(self):
        z_bad = torch.randn_like(self.z)
        policy = RecordingTransformer(output="tuple")
        ref = RecordingTransformer(output="tuple")
        spec = _spec(forward_adapter="generic_transformer")
        loss, info = compute_diffusers_dpo_loss(
            policy, ref, self.scheduler, self.z, z_bad, self.cond,
            self.timesteps, self.noise, spec=spec)
        self.assertEqual(loss.shape, (2,))
        self.assertEqual(set(info), {"dpo_signal", "err_policy_good", "err_policy_bad",
                                     "err_ref_good", "err_ref_bad"})
        for v in info.values():
            self.assertEqual(v.shape, (2,))

    def test_dpo_slice_size_matches_full(self):
        z_bad = torch.randn_like(self.z)
        a_loss, a_info = compute_diffusers_dpo_loss(
            RecordingTransformer(), RecordingTransformer(), self.scheduler,
            self.z, z_bad, self.cond, self.timesteps, self.noise, spec=self.spec)
        b_loss, b_info = compute_diffusers_dpo_loss(
            RecordingTransformer(), RecordingTransformer(), self.scheduler,
            self.z, z_bad, self.cond, self.timesteps, self.noise,
            spec=self.spec, slice_size=1)
        self.assertTrue(torch.allclose(a_loss, b_loss))
        for k in a_info:
            self.assertTrue(torch.allclose(a_info[k], b_info[k]))


# ---------------------------------------------------------------------------
# core/loss_sana.py delegation parity
# ---------------------------------------------------------------------------

class TestLossSanaDelegation(unittest.TestCase):
    def _inputs(self):
        torch.manual_seed(11)
        z = torch.randn(3, 32, 4, 4)
        return z, torch.randn_like(z), torch.rand(3) * 1000, make_cond(b=3)

    def test_compute_sana_loss_bitwise_delegates(self):
        z, noise, t, cond = self._inputs()
        b1, b2 = RecordingTransformer(), RecordingTransformer()
        out1 = compute_sana_loss(b1, FakeScheduler(), z, cond.embeds, cond.mask, t,
                                 noise=noise)
        out2 = compute_diffusers_loss(b2, FakeScheduler(), z, cond, t,
                                      spec=spec_for("sana"), noise=noise)
        for a, b in zip(out1, out2):
            self.assertTrue(torch.equal(a, b))
        self.assertEqual(b1.calls[0].keys(), b2.calls[0].keys())

    def test_compute_sana_loss_slice_parity(self):
        z, noise, t, cond = self._inputs()
        out1 = compute_sana_loss(RecordingTransformer(), FakeScheduler(), z,
                                 cond.embeds, cond.mask, t, noise=noise, slice_size=2)
        out2 = compute_diffusers_loss(RecordingTransformer(), FakeScheduler(), z, cond, t,
                                      spec=spec_for("sana"), noise=noise, slice_size=2)
        for a, b in zip(out1, out2):
            self.assertTrue(torch.equal(a, b))

    def test_compute_sana_dpo_loss_parity(self):
        z, noise, t, cond = self._inputs()
        z_bad = torch.randn_like(z)
        loss_a, info_a = compute_sana_dpo_loss(
            RecordingTransformer(), RecordingTransformer(), FakeScheduler(),
            z, z_bad, cond.embeds, cond.mask, t, noise, beta=0.2, signal_clip=1.0)
        loss_b, info_b = compute_diffusers_dpo_loss(
            RecordingTransformer(), RecordingTransformer(), FakeScheduler(),
            z, z_bad, cond, t, noise, spec=spec_for("sana"), beta=0.2, signal_clip=1.0)
        self.assertTrue(torch.allclose(loss_a, loss_b))
        for k in info_a:
            self.assertTrue(torch.allclose(info_a[k], info_b[k]))

    def test_no_random_noise_matches_explicit(self):
        z, noise, t, cond = self._inputs()
        torch.manual_seed(3)
        a = compute_sana_loss(RecordingTransformer(), FakeScheduler(), z,
                              cond.embeds, cond.mask, t, noise=noise)
        b = compute_sana_loss(RecordingTransformer(), FakeScheduler(), z,
                              cond.embeds, cond.mask, t, noise=noise)
        for x, y in zip(a, b):
            self.assertTrue(torch.equal(x, y))


class TestQwenImageChannelNorm(unittest.TestCase):
    """Krea 2's AutoencoderKLQwenImage ships per-channel latents_mean/std with no
    scaling_factor. The shared channel normalizer derives its broadcast shape
    from latents.ndim: a hardcoded 5D view made 4D image latents broadcast into
    a 5D result instead of normalizing per channel (bd 59f)."""

    def _vae(self, latent):
        cfg = FakeConfig(z_dim=16,
                         latents_mean=[0.1 * i - 0.75 for i in range(16)],
                         latents_std=[1.0 + 0.2 * (i % 5) for i in range(16)])
        vae = FakeVAE(cfg, lambda imgs: FakeKLOutput(FakeVAEDist(latent, latent)))
        return vae, cfg

    def test_4d_latents_stay_4d_and_normalize_per_channel(self):
        latent = torch.randn(2, 16, 5, 3)
        vae, cfg = self._vae(latent)
        model = FakeModel(TRAIN_BASE_SPECS["krea2"], vae)
        out = encode_latents(model, torch.zeros(2, 3, 40, 24), torch.device("cpu"))
        mean = torch.tensor(cfg.latents_mean, dtype=torch.float32).view(1, 16, 1, 1)
        std = torch.tensor(cfg.latents_std, dtype=torch.float32).view(1, 16, 1, 1)
        self.assertEqual(out.ndim, 4)
        self.assertTrue(torch.allclose(out, (latent - mean) / std))

    def test_5d_video_latents_unaffected(self):
        """The sana-video (s78 parity) path keeps its exact 5D normalization."""
        latent = torch.randn(1, 16, 2, 4, 4)
        vae, cfg = self._vae(latent)
        model = FakeModel(TRAIN_BASE_SPECS["sana-video"], vae)
        out = encode_latents(model, torch.zeros(1, 3, 2, 8, 8), torch.device("cpu"))
        mean = torch.tensor(cfg.latents_mean, dtype=torch.float32).view(1, 16, 1, 1, 1)
        std = torch.tensor(cfg.latents_std, dtype=torch.float32).view(1, 16, 1, 1, 1)
        self.assertTrue(torch.equal(out, (latent - mean) / std))


class TestLayerStackedConditioning(unittest.TestCase):
    """Krea 2 conditions with (B, N, num_text_layers, dim) — 4D embeds whose
    sequence axis is still dim 1. Every batch-merge helper must pad THAT axis."""

    def test_cat_pads_sequence_axis_not_layer_axis(self):
        short = ConditioningBatch(embeds=torch.ones(1, 3, 12, 8),
                                  mask=torch.ones(1, 3, dtype=torch.long))
        long = ConditioningBatch(embeds=torch.full((1, 5, 12, 8), 2.0),
                                 mask=torch.ones(1, 5, dtype=torch.long))
        merged = ConditioningBatch.cat([short, long])
        self.assertEqual(tuple(merged.embeds.shape), (2, 5, 12, 8))
        self.assertTrue(torch.equal(merged.embeds[1], torch.full((5, 12, 8), 2.0)))
        self.assertTrue(torch.equal(merged.embeds[0, 3:], torch.zeros(2, 12, 8)))
        self.assertEqual(merged.mask[0].tolist(), [1, 1, 1, 0, 0])

    def test_trim_and_pad_batch_keeps_layer_axis(self):
        items = [
            ConditioningBatch(embeds=torch.ones(1, 6, 4, 8),
                              mask=torch.tensor([[1, 1, 1, 0, 0, 0]])),
            ConditioningBatch(embeds=torch.ones(1, 2, 4, 8) * 3,
                              mask=torch.ones(1, 2, dtype=torch.long)),
        ]
        merged = ConditioningBatch.trim_and_pad_batch(items)
        self.assertEqual(tuple(merged.embeds.shape), (2, 3, 4, 8))  # trimmed 6→3, padded 2→3
        self.assertEqual(merged.mask.tolist(), [[1, 1, 1], [1, 1, 0]])

    def test_apply_cond_dropout_expands_4d_null(self):
        batch = ConditioningBatch(embeds=torch.ones(2, 4, 3, 5),
                                  mask=torch.ones(2, 4, dtype=torch.long))
        null = ConditioningBatch(embeds=torch.zeros(1, 2, 3, 5),
                                 mask=torch.zeros(1, 2, dtype=torch.long))
        out = batch.apply_cond_dropout(torch.tensor([True, False]), null)
        self.assertEqual(tuple(out.embeds.shape), (2, 4, 3, 5))
        self.assertTrue(torch.equal(out.embeds[0], torch.zeros(4, 3, 5)))
        self.assertTrue(torch.equal(out.embeds[1], torch.ones(4, 3, 5)))

    def test_3d_layout_is_unchanged(self):
        embeds = torch.arange(2 * 3 * 4, dtype=torch.float32).reshape(2, 3, 4)
        merged = ConditioningBatch.cat([
            ConditioningBatch(embeds=embeds[:1]),
            ConditioningBatch(embeds=embeds[1:]),
        ])
        self.assertTrue(torch.equal(merged.embeds, embeds))


class TestZimageConditioningEncoder(unittest.TestCase):
    """core/conditioning._encode_zimage: ZImagePipeline hands back a LIST of
    unpadded (N_i, cap_feat_dim) tensors; the encoder re-pads them into the
    standard batch layout so slicing/caching keep working (bd s6t.6)."""

    def _model(self, by_caption):
        """Fake pipeline whose encode_prompt returns ONE unpadded (N_i, C) tensor
        per caption, exactly like ZImagePipeline._encode_prompt."""
        class Pipe:
            def __init__(self):
                self.calls = []

            def encode_prompt(self, prompts, device=None,
                              do_classifier_free_guidance=True, max_sequence_length=None):
                self.calls.append((list(prompts), do_classifier_free_guidance,
                                   max_sequence_length))
                return [by_caption[p] for p in prompts], []

        model = FakeCondModel(TRAIN_BASE_SPECS["zimage"])
        model.pipe = Pipe()
        return model

    def test_ragged_lists_are_repadded_with_trailing_mask(self):
        first = torch.arange(3 * 4).reshape(3, 4).float()
        second = torch.arange(5 * 4).reshape(5, 4).float()
        model = self._model({"a": first, "b": second})
        cond = encode_conditioning(model, ["a", "b"], torch.device("cpu"))
        # no negative pass: guidance-free training uses cond-dropout instead
        self.assertFalse(model.pipe.calls[0][1])
        self.assertEqual(model.pipe.calls[0][2], 300)      # model.max_sequence_length
        self.assertEqual(tuple(cond.embeds.shape), (2, 5, 4))
        self.assertEqual(cond.mask.tolist(), [[1, 1, 1, 0, 0], [1, 1, 1, 1, 1]])
        self.assertTrue(torch.equal(cond.embeds[0, :3], first))
        self.assertTrue(torch.equal(cond.embeds[1], second))

    def test_slice_size_matches_full_batch(self):
        by_caption = {"a": torch.randn(3, 4), "b": torch.randn(5, 4)}
        full = encode_conditioning(self._model(by_caption), ["a", "b"], torch.device("cpu"))
        sliced = encode_conditioning(self._model(by_caption), ["a", "b"], torch.device("cpu"),
                                     slice_size=1)
        self.assertEqual(sliced.embeds.shape, full.embeds.shape)
        self.assertTrue(torch.equal(sliced.embeds, full.embeds))
        self.assertTrue(torch.equal(sliced.mask, full.mask))

    def test_rejects_unragged_pipeline_output(self):
        # a batched 3D tensor instead of per-prompt 2D tensors
        model = self._model({"a": torch.randn(1, 3, 4)})
        with self.assertRaises(ValueError):
            encode_conditioning(model, ["a"], torch.device("cpu"))


class RecordingZImageTransformer(nn.Module):
    """Stands in for ZImageTransformer2DModel's positional list API
    (x, t, cap_feats); scales each per-image latent so the adapter's
    stack/squeeze/negate path is checkable."""

    def __init__(self, scale=0.5):
        super().__init__()
        self.scale = scale
        self.calls = []

    def forward(self, x, t, cap_feats, return_dict=True, **kwargs):
        self.calls.append(FakeConfig(x=list(x), t=t, cap_feats=list(cap_feats)))
        return (types.SimpleNamespace(sample=[img * self.scale for img in x]),) \
            if return_dict else ([img * self.scale for img in x],)


class RecordingKrea2Transformer(nn.Module):
    """Stands in for Krea2Transformer2DModel: echoes the packed latents back
    unchanged, so the adapter's pack→unpack round-trip must be exact."""

    def __init__(self, in_channels=64):
        super().__init__()
        self.config = FakeConfig(in_channels=in_channels)
        self.calls = []

    def forward(self, hidden_states=None, encoder_hidden_states=None, timestep=None,
                position_ids=None, encoder_attention_mask=None, return_dict=True, **kwargs):
        self.calls.append(FakeConfig(hidden_states=hidden_states,
                                     encoder_hidden_states=encoder_hidden_states,
                                     timestep=timestep, position_ids=position_ids,
                                     encoder_attention_mask=encoder_attention_mask))
        return (hidden_states,)


class TestZimageAdapterContract(unittest.TestCase):
    """core/loss_diffusers._forward_zimage's claims about pipeline_z_image.py:
    per-image (C, 1, H, W) list, reversed flow time, unpadded caption list,
    and the negated-velocity convention (bd s6t.6)."""

    def setUp(self):
        self.spec = TRAIN_BASE_SPECS["zimage"]
        torch.manual_seed(11)
        self.z = torch.randn(2, 16, 4, 4)
        self.noise = torch.randn_like(self.z)
        self.timesteps = torch.tensor([250.0, 900.0])
        self.cond = ConditioningBatch(
            embeds=torch.randn(2, 5, 8),
            mask=torch.tensor([[1, 1, 1, 1, 1], [1, 1, 1, 0, 0]]),
        )
        self.scheduler = FakeScheduler()

    def test_forward_kwargs_match_the_pipeline(self):
        backbone = RecordingZImageTransformer()
        _, pred, target = compute_diffusers_loss(
            backbone, self.scheduler, self.z, self.cond, self.timesteps,
            spec=self.spec, noise=self.noise)
        call = backbone.calls[0]
        self.assertEqual([tuple(t.shape) for t in call.x], [(16, 1, 4, 4)] * 2)
        self.assertTrue(torch.allclose(call.t, 1.0 - self.timesteps / 1000))
        self.assertEqual([int(c.shape[0]) for c in call.cap_feats], [5, 3])
        self.assertEqual(tuple(pred.shape), tuple(self.z.shape))
        # the adapter flips the model's negated velocity back into ε − z₀ space
        noisy = self.scheduler.add_noise(self.z, self.noise, self.timesteps)
        self.assertTrue(torch.allclose(pred, -0.5 * noisy))
        self.assertTrue(torch.allclose(target, self.noise - self.z))

    def test_rejects_5d_latents(self):
        with self.assertRaises(ValueError):
            compute_diffusers_loss(RecordingZImageTransformer(), self.scheduler,
                                   self.z.unsqueeze(2), self.cond, self.timesteps,
                                   spec=self.spec, noise=self.noise.unsqueeze(2))


class TestKrea2AdapterContract(unittest.TestCase):
    """core/loss_diffusers._forward_krea2: patch-packed latents, explicit
    position_ids, flow time in [0, 1], and an exact pack→unpack round-trip."""

    def setUp(self):
        self.spec = TRAIN_BASE_SPECS["krea2"]
        torch.manual_seed(13)
        self.z = torch.randn(2, 16, 4, 4)
        self.noise = torch.randn_like(self.z)
        self.timesteps = torch.tensor([100.0, 700.0])
        self.cond = ConditioningBatch(
            embeds=torch.randn(2, 5, 3, 8),
            mask=torch.tensor([[1, 1, 1, 1, 0], [1, 1, 1, 1, 1]]),
        )
        self.scheduler = FakeScheduler()

    def test_packs_latents_and_builds_position_ids(self):
        backbone = RecordingKrea2Transformer(in_channels=64)
        loss, pred, _ = compute_diffusers_loss(
            backbone, self.scheduler, self.z, self.cond, self.timesteps,
            spec=self.spec, noise=self.noise)
        call = backbone.calls[0]
        self.assertEqual(tuple(call.hidden_states.shape), (2, 4, 64))   # 2×2 grid, 16ch × 2²
        self.assertEqual(tuple(call.position_ids.shape), (5 + 4, 3))    # text rows then image rows
        self.assertTrue(torch.allclose(call.timestep, self.timesteps / 1000))
        # SDPA needs a bool mask; the adapter normalizes whatever arrived
        self.assertTrue(call.encoder_attention_mask.dtype == torch.bool)
        self.assertTrue(torch.equal(call.encoder_attention_mask, self.cond.mask.bool()))
        self.assertTrue(torch.equal(call.encoder_hidden_states, self.cond.embeds))
        # identity backbone ⇒ pack then unpack must return the noisy latents exactly
        noisy = self.scheduler.add_noise(self.z, self.noise, self.timesteps)
        self.assertTrue(torch.equal(pred, noisy))
        self.assertEqual(tuple(loss.shape), tuple(self.z.shape))
        self.assertTrue(torch.isfinite(loss).all())

    def test_packing_order_matches_pipeline(self):
        """Reproduces Krea2Pipeline._pack_latents on the same tensor."""
        backbone = RecordingKrea2Transformer(in_channels=64)
        compute_diffusers_loss(backbone, self.scheduler, self.z, self.cond,
                              self.timesteps, spec=self.spec, noise=self.noise)
        packed = backbone.calls[0].hidden_states
        # what the pipeline would have packed: the *noisy* latents
        noisy = self.scheduler.add_noise(self.z, self.noise, self.timesteps)
        p = 2
        manual = (
            noisy.view(2, 16, 4 // p, p, 4 // p, p)
            .permute(0, 2, 4, 1, 3, 5)
            .reshape(2, 4, 16 * p * p)
        )
        self.assertTrue(torch.allclose(packed, manual))

    def test_rejects_3d_conditioning(self):
        bad_cond = ConditioningBatch(embeds=torch.randn(2, 5, 8),
                                     mask=torch.ones(2, 5, dtype=torch.long))
        with self.assertRaises(ValueError):
            compute_diffusers_loss(RecordingKrea2Transformer(), self.scheduler, self.z,
                                   bad_cond, self.timesteps, spec=self.spec,
                                   noise=self.noise)

    def test_patch_size_derivation_fails_loudly(self):
        from core.loss_diffusers import _krea2_patch_size
        self.assertEqual(_krea2_patch_size(RecordingKrea2Transformer(64), 16), 2)
        with self.assertRaises(ValueError):      # 70 / 16 is not a square patch
            _krea2_patch_size(RecordingKrea2Transformer(70), 16)


class TestRealTinyBackbones(unittest.TestCase):
    """The two adapters were written against diffusers 0.42.1's real model
    APIs. Prove it on randomly-initialized tiny transformers (zero downloads,
    CPU) including a backward pass, and pin that the specs' LoRA target names
    actually exist on those architectures."""

    @staticmethod
    def _tiny_zimage():
        from diffusers import ZImageTransformer2DModel
        return ZImageTransformer2DModel(
            in_channels=16, dim=64, n_layers=2, n_refiner_layers=1,
            n_heads=2, n_kv_heads=2, cap_feat_dim=8, axes_dims=[8, 12, 12],
        )

    @staticmethod
    def _tiny_krea2():
        from diffusers import Krea2Transformer2DModel
        return Krea2Transformer2DModel(
            in_channels=64, num_layers=1, attention_head_dim=16,
            num_attention_heads=4, num_key_value_heads=2, intermediate_size=32,
            timestep_embed_dim=16, text_hidden_dim=8, num_text_layers=3,
            text_num_attention_heads=2, text_num_key_value_heads=2,
            text_intermediate_size=32, axes_dims_rope=(4, 8, 4),
        )

    def _run_step(self, backbone, spec, cond):
        torch.manual_seed(17)
        z = torch.randn(2, spec.latent_channels, 4, 4)
        loss, pred, target = compute_diffusers_loss(
            backbone, FakeScheduler(), z, cond, torch.tensor([300.0, 800.0]),
            spec=spec, noise=torch.randn_like(z))
        self.assertEqual(tuple(pred.shape), tuple(z.shape))
        self.assertEqual(tuple(target.shape), tuple(z.shape))
        self.assertTrue(torch.isfinite(loss).all())
        loss.mean().backward()
        trained = [n for n, p in backbone.named_parameters()
                   if p.grad is not None and p.grad.abs().sum() > 0]
        self.assertTrue(trained, "backward produced no nonzero gradients")
        return backbone

    def test_zimage_forward_and_backward(self):
        cond = ConditioningBatch(embeds=torch.randn(2, 6, 8),
                                 mask=torch.ones(2, 6, dtype=torch.long))
        self._run_step(self._tiny_zimage(), TRAIN_BASE_SPECS["zimage"], cond)

    def test_krea2_forward_and_backward(self):
        cond = ConditioningBatch(embeds=torch.randn(2, 6, 3, 8),
                                 mask=torch.ones(2, 6, dtype=torch.long))
        self._run_step(self._tiny_krea2(), TRAIN_BASE_SPECS["krea2"], cond)

    def test_lora_targets_are_real_linear_modules(self):
        for backbone, spec in ((self._tiny_zimage(), TRAIN_BASE_SPECS["zimage"]),
                              (self._tiny_krea2(), TRAIN_BASE_SPECS["krea2"])):
            linear_names = [name for name, mod in backbone.named_modules()
                            if isinstance(mod, nn.Linear)]
            for target in spec.lora_targets["backbone"]:
                matches = [n for n in linear_names if n.endswith(target)]
                self.assertTrue(matches,
                                f"{spec.id}: lora target {target!r} matches no Linear layer")
            # the attention-only default must not accidentally reach the FFNs
            self.assertFalse([n for n in linear_names
                              if any(n.endswith(t) for t in ("w1", "w2", "up", "down"))
                              and any(n.endswith(t) for t in spec.lora_targets["backbone"])])


if __name__ == "__main__":
    unittest.main()
