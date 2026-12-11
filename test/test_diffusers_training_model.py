"""
Unit tests for model/diffusers_training_model.py (bd EveryDream2trainer-s6t.2).

Zero downloads, CPU only: the pipeline loader is exercised against a fake
pipeline class (registered under a synthetic TrainBaseSpec) wrapping tiny
real diffusers/PEFT objects, so every load-arg invariant is asserted against
the real libraries:

- dtype= kwarg passed (never torch_dtype=)
- mixed quantization quant_mapping (transformers vs diffusers BitsAndBytesConfig,
  VAE absent, QLoRA gated on --lora, is_kbit_prepared flag)
- _is_dispatched no-.to() invariant
- trust_remote_code gate + load_error_hint wrapping
- reinit_scheduler after load
- flow-shift precedence (CLI arg > spec default)
- --training_adapter path splitting, dual-adapter freeze,
  disable_training_adapter() context manager, save excludes training_adapter
- backbone_ema/transformer_ema alias setter synchronization
- save_diffusers_model / resume round-trip on disk
- apply_lora_training_config parameterization (defaults unchanged)
"""
import json
import os
import tempfile
import types
import unittest
from argparse import Namespace
from contextlib import ExitStack
from unittest import mock

import diffusers
import torch
from diffusers import FlowMatchEulerDiscreteScheduler, SanaTransformer2DModel
from safetensors.torch import save_file

from model.bases import TrainBaseSpec, TrainCapabilities
from model.diffusers_training_model import (
    DiffusersTrainingModel,
    _build_quant_mapping,
    _detect_adapter_prefix,
    _detect_prequantized,
    _is_dispatched,
    _split_adapter_path,
    load_diffusers_model,
    parse_pipeline_max_memory,
    save_diffusers_lora,
    save_diffusers_model,
)
from model.training_model import apply_lora_training_config


# ---------------------------------------------------------------------------
# Fakes
# ---------------------------------------------------------------------------

SANA_CAPS = TrainCapabilities(
    lora_trainable=True, te_trainable=False, flow_matching=True,
    self_flow_ok=True, dpo_ok=True, teacher_distill_ok=True,
    quantization_infer=True, quantization_trainable=True,
)

QLORA_SPEC = TrainBaseSpec(
    id="fake-sana",
    label="Fake SANA",
    pipeline_class="FakeSanaPipeline",
    backbone_class="SanaTransformer2DModel",
    vae_class="AutoencoderDC",
    dtype_policy="bfloat16",
    quantize_infer=("text_encoder",),
    quantize_trainable=("transformer",),
    resolution_step=32,
    latent_channels=32,
    latent_norm_kind="scaling_factor",
    default_latent_sample="sample",
    conditioning_kind="gemma_chi",
    default_max_sequence_length=300,
    forward_adapter="sana",
    lora_targets={"backbone": ("to_q", "to_k", "to_v", "to_out.0")},
    capabilities=SANA_CAPS,
)

VIDEO_SPEC = TrainBaseSpec(
    id="fake-sana-video",
    label="Fake SANA Video",
    pipeline_class="FakeSanaVideoPipeline",
    backbone_class="SanaTransformer2DModel",
    vae_class="AutoencoderKLWan",
    dtype_policy="bfloat16",
    quantize_infer=("text_encoder",),
    quantize_trainable=(),
    is_video=True,
    resolution_step=32,
    latent_channels=16,
    latent_norm_kind="wan_channel_norm",
    default_latent_sample="mode",
    conditioning_kind="gemma_chi",
    default_max_sequence_length=300,
    default_flow_shift=3.0,
    forward_adapter="sana",
    lora_targets={"backbone": ("to_q", "to_k", "to_v", "to_out.0")},
    capabilities=TrainCapabilities(
        lora_trainable=True, te_trainable=False, flow_matching=True,
        self_flow_ok=False, dpo_ok=True, teacher_distill_ok=True,
        quantization_infer=True,
    ),
)


def tiny_transformer(seed=0):
    torch.manual_seed(seed)
    return SanaTransformer2DModel(
        num_attention_heads=2, attention_head_dim=16, num_layers=1,
        num_cross_attention_heads=2, cross_attention_head_dim=16,
        cross_attention_dim=32,
    )


class _FakeTextEncoder(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = torch.nn.Linear(8, 8)


class _FakeVae(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = torch.nn.Linear(4, 4)
        self.config = types.SimpleNamespace(scaling_factor=1.5342)
        self.to_calls = []

    def to(self, *args, **kwargs):
        self.to_calls.append((args, kwargs))
        return super().to(*args, **kwargs)


class _RecordingPipeline:
    """Stand-in for SanaPipeline/SanaVideoPipeline classes."""

    from_pretrained_calls = []   # reset per test
    instances = []

    def __init__(self, **components):
        self.__dict__.update(components)
        self.text_encoder_2 = None
        self.tokenizer_2 = None
        self.saved_lora_calls = []
        _RecordingPipeline.instances.append(self)

    @classmethod
    def from_pretrained(cls, model_id, **kwargs):
        cls.from_pretrained_calls.append({"model_id": model_id, **kwargs})
        pipe = cls(
            transformer=tiny_transformer(),
            text_encoder=_FakeTextEncoder(),
            tokenizer=object(),
            vae=_FakeVae(),
            scheduler=FlowMatchEulerDiscreteScheduler(num_train_timesteps=1000),
        )
        return pipe

    @property
    def device(self):
        return next(self.transformer.parameters()).device

    @property
    def dtype(self):
        return next(self.transformer.parameters()).dtype

    def load_lora_weights(self, path, **kwargs):
        self.last_load_kwargs = {"path": path, **kwargs}
        # Mimic the real mixin: attach the named PEFT adapter to the backbone.
        adapter_name = kwargs.get("adapter_name", "default")
        if adapter_name not in getattr(self.transformer, "peft_config", {}):
            from peft import LoraConfig
            self.transformer.add_adapter(
                LoraConfig(r=2, lora_alpha=2, init_lora_weights=True,
                           target_modules=["to_q", "to_k", "to_v", "to_out.0"]),
                adapter_name=adapter_name,
            )

    def save_lora_weights(self, save_directory, transformer_lora_layers=None, **kwargs):
        self.saved_lora_calls.append(
            {"save_directory": save_directory, "layers": transformer_lora_layers, **kwargs}
        )


class _RecordingVideoPipeline(_RecordingPipeline):
    pass


def base_args(**overrides) -> Namespace:
    args = Namespace(
        model_id="fake/Sana-Fake_diffusers",
        te_quantization="none",
        backbone_quantization="none",
        is_video=False,
        lora=False,
        lora_resume=None,
        training_adapter=None,
        resume_from=None,
        anchor_reg_alpha=0,
        anchor_reg_cpu_offload=False,
        teacher=None,
        teacher_model_id=None,
        self_flow_p=0,
        gradient_checkpointing=False,
        trust_remote_code=False,
        max_sequence_length=None,
        complex_human_instruction=[],
        sana_flow_shift=None,
        sana_video_vae_dtype="bf16",
        disable_textenc_training=True,
        disable_unet_training=False,
        lora_rank=4,
        lora_alpha=4,
        ema_decay_rate=None,
        ema_strength_target=None,
    )
    for k, v in overrides.items():
        setattr(args, k, v)
    return args


class _FakeRegistry(ExitStack):
    """Register fake pipeline classes under the diffusers module namespace."""

    def __init__(self, **named_classes):
        super().__init__()
        self._named = named_classes

    def __enter__(self):
        _RecordingPipeline.from_pretrained_calls = []
        _RecordingPipeline.instances = []
        for name, cls in self._named.items():
            self.enter_context(mock.patch.object(diffusers, name, cls, create=True))
        return super().__enter__()


# ---------------------------------------------------------------------------
# Container tests (no loading)
# ---------------------------------------------------------------------------

def make_model(spec=QLORA_SPEC, **overrides) -> DiffusersTrainingModel:
    kwargs = dict(
        spec=spec,
        backbone=tiny_transformer(),
        text_encoder=_FakeTextEncoder(),
        tokenizer=object(),
        vae=_FakeVae(),
        noise_scheduler=FlowMatchEulerDiscreteScheduler(num_train_timesteps=1000),
        model_id="fake/model",
    )
    kwargs.update(overrides)
    return DiffusersTrainingModel(**kwargs)


class TestModelContainer(unittest.TestCase):
    def test_unet_transformer_aliases(self):
        model = make_model()
        self.assertIs(model.unet, model.backbone)
        self.assertIs(model.transformer, model.backbone)

    def test_transformer_ema_alias_single_field(self):
        model = make_model()
        ema_a, ema_b = tiny_transformer(1), tiny_transformer(2)
        model.transformer_ema = ema_a
        self.assertIs(model.backbone_ema, ema_a)
        model.backbone_ema = ema_b
        self.assertIs(model.transformer_ema, ema_b)
        # One real field only — no independent storage behind the alias.
        self.assertNotIn("transformer_ema", model.__dict__)

    def test_legacy_state_slot_aliases(self):
        model = make_model()
        t = tiny_transformer(3)
        model.teacher_transformer = t
        self.assertIs(model.teacher_backbone, t)
        model.dpo_reference_transformer = t
        self.assertIs(model.dpo_reference_backbone, t)

    def test_spec_derived_flags(self):
        model = make_model()
        self.assertFalse(model.is_sdxl)
        self.assertFalse(model.is_video)
        self.assertTrue(model.is_flow_matching)
        video = make_model(spec=VIDEO_SPEC)
        self.assertTrue(video.is_video)

    def test_dispatched_modules_never_moved(self):
        model = make_model()
        model.vae._hf_hook = types.SimpleNamespace()
        before = len(model.vae.to_calls)
        model.load_vae_to_device("cpu")
        self.assertEqual(len(model.vae.to_calls), before)
        model.text_encoder._hf_hook = types.SimpleNamespace()
        moved = {"called": False}
        orig = model.text_encoder.to
        def spy(*a, **k):
            moved["called"] = True
            return orig(*a, **k)
        model.text_encoder.to = spy
        model.load_textenc_to_device("cpu")
        self.assertFalse(moved["called"])
        # Undispatched: the move happens.
        del model.vae._hf_hook
        model.load_vae_to_device("cpu")
        self.assertGreater(len(model.vae.to_calls), before)

    def test_is_dispatched_bnb_quantizer(self):
        plain = torch.nn.Linear(2, 2)
        self.assertFalse(_is_dispatched(plain))
        plain.hf_quantizer = object()
        self.assertTrue(_is_dispatched(plain))

    def test_disable_training_adapter(self):
        calls = []
        backbone = tiny_transformer()
        backbone.set_adapters = lambda names: calls.append(list(names))
        model = make_model(backbone=backbone, has_training_adapter=True)
        with model.disable_training_adapter():
            self.assertEqual(calls[-1], ["default"])
        self.assertEqual(calls[-1], ["training_adapter", "default"])

        # Restored even when the body raises.
        with self.assertRaises(RuntimeError):
            with model.disable_training_adapter():
                raise RuntimeError("sampling blew up")
        self.assertEqual(calls[-1], ["training_adapter", "default"])

    def test_disable_training_adapter_noop(self):
        backbone = tiny_transformer()
        backbone.set_adapters = lambda names: self.fail("no-op expected")
        model = make_model(backbone=backbone, has_training_adapter=False)
        with model.disable_training_adapter():
            pass


# ---------------------------------------------------------------------------
# Quantization mapping
# ---------------------------------------------------------------------------

class TestQuantMapping(unittest.TestCase):
    def test_mixed_te_and_backbone_mapping(self):
        from transformers import BitsAndBytesConfig as TransformersBnB
        from diffusers import BitsAndBytesConfig as DiffusersBnB, PipelineQuantizationConfig

        args = base_args(te_quantization="int4", backbone_quantization="int8", lora=True)
        mapping = _build_quant_mapping(args, QLORA_SPEC)
        self.assertEqual(set(mapping), {"text_encoder", "transformer"})
        self.assertNotIn("vae", mapping)
        self.assertIsInstance(mapping["text_encoder"], TransformersBnB)
        self.assertTrue(mapping["text_encoder"].load_in_4bit)
        self.assertEqual(mapping["text_encoder"].bnb_4bit_quant_type, "nf4")
        self.assertIs(mapping["text_encoder"].bnb_4bit_compute_dtype, torch.bfloat16)
        self.assertTrue(mapping["text_encoder"].bnb_4bit_use_double_quant)
        self.assertIsInstance(mapping["transformer"], DiffusersBnB)
        self.assertTrue(mapping["transformer"].load_in_8bit)
        # The real PipelineQuantizationConfig accepts this mapping (isinstance
        # validation) and rejects mixing modes:
        PipelineQuantizationConfig(quant_mapping=mapping)

    def test_torchao_backbone_and_te_use_their_own_config_classes(self):
        """torchao_* resolves to TorchAoConfig from the *loading* library, mirroring
        the bitsandbytes split (transformers for the frozen encoder, diffusers for
        the trainable backbone) — each from_pretrained only accepts its own."""
        from diffusers import PipelineQuantizationConfig, TorchAoConfig as DiffusersTorchAo
        from transformers import TorchAoConfig as TransformersTorchAo

        args = base_args(te_quantization="torchao_int8", backbone_quantization="torchao_fp8",
                         lora=True)
        mapping = _build_quant_mapping(args, QLORA_SPEC)
        self.assertIsInstance(mapping["text_encoder"], TransformersTorchAo)
        self.assertNotIsInstance(mapping["text_encoder"], DiffusersTorchAo)
        self.assertIsInstance(mapping["transformer"], DiffusersTorchAo)
        self.assertEqual(type(mapping["text_encoder"].quant_type).__name__,
                         "Int8WeightOnlyConfig")
        self.assertEqual(type(mapping["transformer"].quant_type).__name__,
                         "Float8WeightOnlyConfig")
        # the mixed-backend mapping still validates as a pipeline-level config
        PipelineQuantizationConfig(quant_mapping=mapping)

    def test_bnb_alias_matches_the_bare_spelling(self):
        """int4 and bnb_int4 are the same thing (the bare names predate the backend
        axis and must not change meaning)."""
        plain = _build_quant_mapping(base_args(backbone_quantization="int4", lora=True),
                                     QLORA_SPEC)
        alias = _build_quant_mapping(base_args(backbone_quantization="bnb_int4", lora=True),
                                     QLORA_SPEC)
        self.assertIs(type(plain["transformer"]), type(alias["transformer"]))
        self.assertTrue(alias["transformer"].load_in_4bit)
        self.assertEqual(alias["transformer"].bnb_4bit_quant_type, "nf4")

    def test_unknown_quant_mode_raises_instead_of_silently_loading_fp(self):
        # previously any unrecognized string quietly meant "no quantization"
        for mode in ("int2", "banana", "torchao_int16", "bnb_fp8", "fp4"):
            with self.subTest(mode=mode):
                with self.assertRaises(ValueError):
                    _build_quant_mapping(base_args(backbone_quantization=mode, lora=True),
                                         QLORA_SPEC)

    def test_qlora_requires_lora(self):
        args = base_args(backbone_quantization="int4", lora=False)
        with self.assertRaises(ValueError) as ctx:
            _build_quant_mapping(args, QLORA_SPEC)
        self.assertIn("--lora", str(ctx.exception))

    def test_base_without_trainable_quant_capability_rejected(self):
        args = base_args(backbone_quantization="int4", lora=True)
        with self.assertRaises(ValueError):
            _build_quant_mapping(args, VIDEO_SPEC)   # quantize_trainable == ()

    def test_base_without_infer_quant_capability_rejected(self):
        spec = TrainBaseSpec(
            **{**QLORA_SPEC.__dict__, "capabilities": TrainCapabilities(
                lora_trainable=True, te_trainable=False, flow_matching=True,
                self_flow_ok=False, dpo_ok=False, teacher_distill_ok=False,
                quantization_infer=False)}
        )
        args = base_args(te_quantization="int8")
        with self.assertRaises(ValueError):
            _build_quant_mapping(args, spec)


# ---------------------------------------------------------------------------
# Loader
# ---------------------------------------------------------------------------

class TestLoadDiffusersModel(unittest.TestCase):
    def test_dtype_kwarg_and_defaults(self):
        with _FakeRegistry(FakeSanaPipeline=_RecordingPipeline):
            model = load_diffusers_model(base_args(), QLORA_SPEC)
        call = _RecordingPipeline.from_pretrained_calls[0]
        self.assertIs(call["dtype"], torch.bfloat16)
        self.assertNotIn("torch_dtype", call)
        self.assertNotIn("quantization_config", call)
        self.assertNotIn("device_map", call)
        self.assertIsInstance(model, DiffusersTrainingModel)
        self.assertIs(model.spec, QLORA_SPEC)
        self.assertIs(model.loaded_pipeline_class, _RecordingPipeline)
        # frozen:
        self.assertFalse(any(p.requires_grad for p in model.text_encoder.parameters()))
        self.assertFalse(any(p.requires_grad for p in model.vae.parameters()))
        # training scheduler wrapped
        from core.flow_match_model import TrainFlowMatchEulerDiscreteScheduler
        self.assertIsInstance(model.noise_scheduler, TrainFlowMatchEulerDiscreteScheduler)

    def test_per_module_dtype_dict(self):
        spec = TrainBaseSpec(**{**QLORA_SPEC.__dict__,
                                "dtype_policy": {"default": "bfloat16", "vae": "float32"}})
        with _FakeRegistry(FakeSanaPipeline=_RecordingPipeline):
            load_diffusers_model(base_args(), spec)
        call = _RecordingPipeline.from_pretrained_calls[0]
        self.assertEqual(
            call["dtype"], {"default": torch.bfloat16, "vae": torch.float32}
        )

    def test_video_spec_default_flow_shift_applied(self):
        with _FakeRegistry(FakeSanaVideoPipeline=_RecordingVideoPipeline):
            model = load_diffusers_model(base_args(is_video=True), VIDEO_SPEC)
        self.assertEqual(model.noise_scheduler.shift, 3.0)

    def test_cli_flow_shift_beats_spec_default(self):
        with _FakeRegistry(FakeSanaVideoPipeline=_RecordingVideoPipeline):
            model = load_diffusers_model(base_args(is_video=True, sana_flow_shift=1.0), VIDEO_SPEC)
        self.assertEqual(model.noise_scheduler.shift, 1.0)


# ---------------------------------------------------------------------------
# --pipeline_max_memory (bd 955)
# ---------------------------------------------------------------------------

class TestParsePipelineMaxMemory(unittest.TestCase):

    def test_none_and_empty(self):
        self.assertIsNone(parse_pipeline_max_memory(None))
        self.assertIsNone(parse_pipeline_max_memory(""))
        self.assertIsNone(parse_pipeline_max_memory("   "))

    def test_bare_size_is_cpu_budget(self):
        self.assertEqual(parse_pipeline_max_memory("40GiB"), {"cpu": "40GiB"})

    def test_json_object_normalizes_keys(self):
        got = parse_pipeline_max_memory('{"cpu": "40GiB", "0": "15GiB"}')
        self.assertEqual(got, {"cpu": "40GiB", 0: "15GiB"})

    def test_int_bytes_value_allowed(self):
        self.assertEqual(parse_pipeline_max_memory('{"cpu": 1000000}'), {"cpu": 1000000})

    def test_bad_json_raises(self):
        with self.assertRaises(ValueError):
            parse_pipeline_max_memory("{oops")

    def test_bad_key_raises(self):
        with self.assertRaises(ValueError):
            parse_pipeline_max_memory('{"gpu0": "1GiB"}')

    def test_bad_size_value_raises(self):
        for bad in ("40", '{"cpu": "lots"}', '{"cpu": true}', '{"cpu": [1]}'):
            with self.assertRaises(ValueError, msg=bad):
                parse_pipeline_max_memory(bad)


class TestPipelineMaxMemoryThreading(unittest.TestCase):

    def test_absent_by_default(self):
        with _FakeRegistry(FakeSanaPipeline=_RecordingPipeline):
            load_diffusers_model(base_args(), QLORA_SPEC)
        self.assertNotIn("max_memory", _RecordingPipeline.from_pretrained_calls[0])

    def test_quantized_load_threads_dict(self):
        with _FakeRegistry(FakeSanaPipeline=_RecordingPipeline):
            load_diffusers_model(
                base_args(te_quantization="int4", pipeline_max_memory='{"cpu": "40GiB"}'),
                QLORA_SPEC)
        call = _RecordingPipeline.from_pretrained_calls[0]
        self.assertEqual(call["max_memory"], {"cpu": "40GiB"})
        self.assertIn("quantization_config", call)
        self.assertEqual(call["device_map"], "balanced")

    def test_unquantized_load_forces_dispatch(self):
        with _FakeRegistry(FakeSanaPipeline=_RecordingPipeline):
            load_diffusers_model(base_args(pipeline_max_memory="40GiB"), QLORA_SPEC)
        call = _RecordingPipeline.from_pretrained_calls[0]
        self.assertEqual(call["max_memory"], {"cpu": "40GiB"})
        self.assertEqual(call["device_map"], "balanced")
        self.assertNotIn("quantization_config", call)

    def test_meta_error_gets_actionable_hint_only_when_quantized(self):
        boom = RuntimeError("Tensor.item() cannot be called on meta tensors")

        def _try(**extra):
            with _FakeRegistry(FakeSanaPipeline=_RecordingPipeline), \
                    mock.patch.object(_RecordingPipeline, "from_pretrained",
                                      side_effect=boom):
                with self.assertRaises(RuntimeError) as cm:
                    load_diffusers_model(base_args(**extra), QLORA_SPEC)
            return str(cm.exception)

        quantized = _try(te_quantization="int4")
        self.assertIn("--pipeline_max_memory", quantized)
        self.assertIn("torchao", quantized)
        plain = _try()
        self.assertNotIn("--pipeline_max_memory", plain)

    def test_te_quantization_builds_pipeline_level_config(self):
        with _FakeRegistry(FakeSanaPipeline=_RecordingPipeline):
            load_diffusers_model(base_args(te_quantization="int4"), QLORA_SPEC)
        call = _RecordingPipeline.from_pretrained_calls[0]
        from diffusers import PipelineQuantizationConfig
        self.assertIsInstance(call["quantization_config"], PipelineQuantizationConfig)
        self.assertEqual(call["device_map"], "balanced")
        self.assertEqual(set(call["quantization_config"].quant_mapping), {"text_encoder"})

    def test_kbit_prepared_flag_set_for_qlora(self):
        with _FakeRegistry(FakeSanaPipeline=_RecordingPipeline), \
             mock.patch("peft.prepare_model_for_kbit_training") as prep, \
             mock.patch.object(SanaTransformer2DModel, "enable_gradient_checkpointing") as ckpt:
            model = load_diffusers_model(
                base_args(backbone_quantization="int8", lora=True, gradient_checkpointing=True),
                QLORA_SPEC,
            )
        self.assertTrue(model.is_kbit_prepared)
        # checkpointing comes from the diffusers API, not peft: peft's path needs
        # get_input_embeddings(), which diffusers ModelMixin does not have
        ckpt.assert_called_once()
        prep.assert_called_once()
        self.assertIs(prep.call_args.args[0], model.backbone)
        self.assertIs(prep.call_args.kwargs["use_gradient_checkpointing"], False)

    def test_torchao_backbone_skips_peft_kbit_prep(self):
        """peft.prepare_model_for_kbit_training is a bitsandbytes helper (it upcasts
        fp16 modules for bnb). TorchAO tensors are plain Parameters holding a tensor
        subclass, so only gradient checkpointing applies — is_kbit_prepared still
        tells the driver not to enable it twice (bd s6t.7)."""
        with _FakeRegistry(FakeSanaPipeline=_RecordingPipeline), \
             mock.patch("peft.prepare_model_for_kbit_training") as prep, \
             mock.patch.object(SanaTransformer2DModel, "enable_gradient_checkpointing") as ckpt:
            model = load_diffusers_model(
                base_args(backbone_quantization="torchao_int8", lora=True,
                          gradient_checkpointing=True),
                QLORA_SPEC,
            )
        self.assertTrue(model.is_kbit_prepared)
        ckpt.assert_called_once()
        prep.assert_not_called()

    def test_trust_remote_code_gate(self):
        spec = TrainBaseSpec(**{**QLORA_SPEC.__dict__,
                                "custom_pipeline": "pipeline_custom",
                                "load_error_hint": "accept the license please"})
        with self.assertRaises(RuntimeError) as ctx:
            load_diffusers_model(base_args(), spec)
        self.assertIn("--trust_remote_code", str(ctx.exception))
        self.assertIn("accept the license please", str(ctx.exception))

    def test_load_error_hint_wrapped(self):
        with _FakeRegistry(FakeSanaPipeline=_RecordingPipeline), \
             mock.patch.object(_RecordingPipeline, "from_pretrained",
                               side_effect=OSError("gated repo")):
            spec = TrainBaseSpec(**{**QLORA_SPEC.__dict__,
                                    "load_error_hint": "check the license"})
            with self.assertRaises(RuntimeError) as ctx:
                load_diffusers_model(base_args(), spec)
        self.assertIn("gated repo", str(ctx.exception))
        self.assertIn("check the license", str(ctx.exception))

    def test_reinit_scheduler_after_load(self):
        rebuilt = {"count": 0}
        original_cls = FlowMatchEulerDiscreteScheduler

        class CountingScheduler(original_cls):
            @classmethod
            def from_config(cls, config, **kwargs):
                rebuilt["count"] += 1
                return original_cls.from_config(config, **kwargs)

        created = {}

        def fake_from_pretrained(model_id, **kwargs):
            original = CountingScheduler(num_train_timesteps=1000)
            original.was_original = True
            pipe = _RecordingPipeline(
                transformer=tiny_transformer(),
                text_encoder=_FakeTextEncoder(),
                tokenizer=object(),
                vae=_FakeVae(),
                scheduler=original,
            )
            created["pipe"] = pipe
            return pipe

        with _FakeRegistry(FakeSanaPipeline=_RecordingPipeline), \
             mock.patch.object(_RecordingPipeline, "from_pretrained",
                               side_effect=fake_from_pretrained):
            # flow_matching off: the re-inited scheduler survives unwrapped,
            # isolating the reinit behaviour from the TrainFlowMatch wrap.
            spec = TrainBaseSpec(**{**QLORA_SPEC.__dict__,
                                    "reinit_scheduler": True,
                                    "capabilities": TrainCapabilities(
                                        lora_trainable=True, te_trainable=False,
                                        flow_matching=False, self_flow_ok=False,
                                        dpo_ok=False, teacher_distill_ok=False,
                                        quantization_infer=True)})
            model = load_diffusers_model(base_args(), spec)
        self.assertEqual(rebuilt["count"], 1)
        self.assertIs(type(model.noise_scheduler), original_cls)
        self.assertFalse(getattr(model.noise_scheduler, "was_original", False))


# ---------------------------------------------------------------------------
# LoRA / training_adapter wiring
# ---------------------------------------------------------------------------

class TestLoRAAdapterWiring(unittest.TestCase):
    def test_split_adapter_path_rules(self):
        with tempfile.TemporaryDirectory() as d:
            f = os.path.join(d, "pytorch_lora_weights.safetensors")
            save_file({"lin.weight": torch.ones(1, 1)}, f)
            self.assertEqual(_split_adapter_path(f), (d, "pytorch_lora_weights.safetensors"))
            self.assertEqual(_split_adapter_path(d), (d, None))
            self.assertEqual(_split_adapter_path("ostris/zimage_turbo_training_adapter"),
                             ("ostris/zimage_turbo_training_adapter", None))

    def test_detect_adapter_prefix(self):
        with tempfile.TemporaryDirectory() as d:
            prefixed = os.path.join(d, "prefixed.safetensors")
            save_file({"transformer.blocks.0.to_q.weight": torch.ones(1, 1)}, prefixed)
            self.assertEqual(_detect_adapter_prefix(prefixed), "transformer")
            bare = os.path.join(d, "bare.safetensors")
            save_file({"blocks.0.to_q.weight": torch.ones(1, 1)}, bare)
            self.assertIsNone(_detect_adapter_prefix(bare))
            self.assertIsNone(_detect_adapter_prefix("org/repo-id"))

    def test_training_adapter_requires_lora(self):
        with _FakeRegistry(FakeSanaPipeline=_RecordingPipeline):
            with self.assertRaises(ValueError) as ctx:
                load_diffusers_model(
                    base_args(lora=False, training_adapter="ostris/zimage_turbo_training_adapter"),
                    QLORA_SPEC,
                )
        self.assertIn("--lora", str(ctx.exception))

    def test_single_file_adapter_split_routed_to_pipeline(self):
        with tempfile.TemporaryDirectory() as d:
            f = os.path.join(d, "pytorch_lora_weights.safetensors")
            save_file({"lin.weight": torch.ones(1, 1)}, f)
            with _FakeRegistry(FakeSanaPipeline=_RecordingPipeline):
                model = load_diffusers_model(
                    base_args(lora=True, training_adapter=f), QLORA_SPEC)
        pipe = _RecordingPipeline.instances[0]
        self.assertEqual(pipe.last_load_kwargs["path"], d)
        self.assertEqual(pipe.last_load_kwargs["weight_name"], "pytorch_lora_weights.safetensors")
        self.assertEqual(pipe.last_load_kwargs["adapter_name"], "training_adapter")
        self.assertTrue(model.has_training_adapter)
        # 'default' came from apply_lora_training_config; both adapters active:
        self.assertEqual(set(model.backbone.peft_config), {"default", "training_adapter"})

    def test_frozen_training_adapter_not_trainable(self):
        with tempfile.TemporaryDirectory() as d:
            f = os.path.join(d, "pytorch_lora_weights.safetensors")
            save_file({"lin.weight": torch.ones(1, 1)}, f)
            with _FakeRegistry(FakeSanaPipeline=_RecordingPipeline):
                model = load_diffusers_model(
                    base_args(lora=True, training_adapter=f), QLORA_SPEC)
        trainable = {n for n, p in model.backbone.named_parameters() if p.requires_grad}
        self.assertFalse(any("training_adapter" in n for n in trainable))
        self.assertTrue(any("default" in n for n in trainable))


# ---------------------------------------------------------------------------
# Savers + resume round-trip
# ---------------------------------------------------------------------------

class TestSavers(unittest.TestCase):
    def _model(self, **overrides):
        return make_model(**overrides)

    def test_backbone_weights_only_roundtrip(self):
        model = self._model()
        with tempfile.TemporaryDirectory() as d:
            ckpt = os.path.join(d, "gs5")
            save_diffusers_model(ckpt, model=model, optimizer=None,
                                 global_step=5, num_samples=42)
            self.assertTrue(os.path.isfile(
                os.path.join(ckpt, "transformer_gs00005_n00042.safetensors")))
            with open(os.path.join(ckpt, "model_id.txt")) as f:
                self.assertEqual(f.read(), "fake/model")

            twin = tiny_transformer(seed=9)   # different weights
            self.assertFalse(torch.equal(
                next(twin.parameters()), next(model.backbone.parameters())))
            from model.diffusers_training_model import _load_backbone_checkpoint
            _load_backbone_checkpoint(twin, os.path.join(ckpt, "transformer_gs00005_n00042.safetensors"))
            for (k1, v1), (k2, v2) in zip(twin.state_dict().items(),
                                          model.backbone.state_dict().items()):
                self.assertTrue(torch.equal(v1, v2), f"mismatch after resume: {k1}")

    def test_ema_sidecar_written_via_alias(self):
        model = self._model()
        model.transformer_ema = tiny_transformer(seed=7)
        with tempfile.TemporaryDirectory() as d:
            save_diffusers_model(d, model=model, optimizer=None, global_step=1, num_samples=1)
            self.assertTrue(os.path.isfile(os.path.join(d, "transformer_ema.safetensors")))

    def test_lora_save_extracts_only_default_adapter(self):
        model = self._model()
        backbone = model.backbone
        from peft import LoraConfig
        cfg = LoraConfig(r=2, lora_alpha=2, init_lora_weights=True,
                         target_modules=["to_q", "to_k", "to_v", "to_out.0"])
        backbone.add_adapter(cfg, adapter_name="training_adapter")
        backbone.add_adapter(cfg, adapter_name="default")

        captured = {}
        from peft.utils import get_peft_model_state_dict as real_get_sd

        def spy_get_sd(module, adapter_name=None, **kwargs):
            captured["adapter_name"] = adapter_name
            return real_get_sd(module, adapter_name=adapter_name, **kwargs)

        with _FakeRegistry(FakeSanaPipeline=_RecordingPipeline), \
             mock.patch("peft.utils.get_peft_model_state_dict", side_effect=spy_get_sd):
            with tempfile.TemporaryDirectory() as d:
                save_diffusers_lora(model=model, save_path=d)
                pipe = _RecordingPipeline.instances[-1]
                self.assertEqual(captured["adapter_name"], "default")
                self.assertEqual(len(pipe.saved_lora_calls), 1)
                self.assertTrue(os.path.isfile(os.path.join(d, "model_id.txt")))

    def test_lora_save_rejects_orphan_training_adapter(self):
        model = self._model()
        from peft import LoraConfig
        model.backbone.add_adapter(
            LoraConfig(r=2, lora_alpha=2, target_modules=["to_q"]),
            adapter_name="training_adapter",
        )
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(RuntimeError):
                save_diffusers_lora(model=model, save_path=d)


# ---------------------------------------------------------------------------
# apply_lora_training_config parameterization
# ---------------------------------------------------------------------------

class TestApplyLoRAConfig(unittest.TestCase):
    def test_defaults_preserved(self):
        backbone = tiny_transformer()
        args = base_args()
        apply_lora_training_config(args, unet=backbone)
        cfg = backbone.peft_config["default"]
        self.assertEqual(set(cfg.target_modules),
                         {"to_k", "to_q", "to_v", "to_out.0"})
        self.assertIn("default", backbone.peft_config)

    def test_custom_targets_and_adapter_name(self):
        backbone = tiny_transformer()
        apply_lora_training_config(
            base_args(), unet=backbone,
            backbone_target_modules=["to_q"], adapter_name="lora2",
        )
        cfg = backbone.peft_config["lora2"]
        self.assertEqual(set(cfg.target_modules), {"to_q"})


# ---------------------------------------------------------------------------
# Pre-quantized MLX-affine loader (bd EveryDream2trainer-8pz / uy8)
# ---------------------------------------------------------------------------

def _pack_mlx_affine_u32(weight: torch.Tensor, group_size: int = 32):
    """Pack a 2-D float weight [out, in] into MLX U32 codes + F32 scales/biases."""
    out_f, in_f = weight.shape
    assert in_f % 4 == 0 and in_f % group_size == 0
    groups = in_f // group_size
    w_g = weight.float().reshape(out_f, groups, group_size)
    biases = w_g.min(dim=-1).values
    span = (w_g.max(dim=-1).values - biases).clamp(min=1e-6)
    scales = span / 255.0
    q = ((w_g - biases.unsqueeze(-1)) / scales.unsqueeze(-1)).round().clamp(0, 255).to(torch.uint8)
    packed = q.reshape(out_f, in_f).contiguous().view(torch.int32)
    return packed, scales.contiguous(), biases.contiguous()


def _make_prequant_zimage_repo(root_dir: str) -> None:
    """Create a minimal zero-download MLX-affine Z-Image repo fixture on disk."""
    from diffusers import ZImageTransformer2DModel

    tr_dir = os.path.join(root_dir, "transformer")
    os.makedirs(tr_dir, exist_ok=True)
    sched_dir = os.path.join(root_dir, "scheduler")
    os.makedirs(sched_dir, exist_ok=True)

    tiny = ZImageTransformer2DModel(
        all_patch_size=(2,), all_f_patch_size=(1,),
        in_channels=16, dim=64, n_layers=1, n_refiner_layers=1,
        n_heads=4, n_kv_heads=4, norm_eps=1e-5, qk_norm=True,
        cap_feat_dim=64, axes_dims=[8, 4, 4], axes_lens=[128, 32, 32],
    )
    tiny.save_config(tr_dir)

    tensors = {}
    layers_meta = []
    for name, param in tiny.state_dict().items():
        if name.endswith(".weight") and param.ndim == 2 and param.shape[1] >= 32 and param.shape[1] % 32 == 0:
            stem = name[: -len(".weight")]
            packed, scales, biases = _pack_mlx_affine_u32(param.data, group_size=32)
            tensors[name] = packed
            tensors[f"{stem}.scales"] = scales
            tensors[f"{stem}.biases"] = biases
            layers_meta.append({"name": stem, "bits": 8, "group_size": 32, "mode": "affine"})
        else:
            tensors[name] = param.data.float().contiguous()
    save_file(tensors, os.path.join(tr_dir, "model-00001-of-00001.safetensors"))

    with open(os.path.join(root_dir, "quantization.json"), "w", encoding="utf-8") as f:
        json.dump({"layers": layers_meta}, f)

    FlowMatchEulerDiscreteScheduler(num_train_timesteps=1000).save_config(sched_dir)


class TestPrequantizedLoader(unittest.TestCase):
    def test_detect_prequantized_modes(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.assertIsNone(_detect_prequantized(tmp))

            qpath = os.path.join(tmp, "quantization.json")
            with open(qpath, "w", encoding="utf-8") as f:
                json.dump({"layers": [{"name": "a", "mode": "affine", "bits": 8}]}, f)
            self.assertEqual(_detect_prequantized(tmp), "mlx_affine")

            with open(qpath, "w", encoding="utf-8") as f:
                json.dump({"mode": "affine"}, f)
            self.assertEqual(_detect_prequantized(tmp), "mlx_affine")

            with open(qpath, "w", encoding="utf-8") as f:
                json.dump({"layers": [{"name": "a", "mode": "fp8"}]}, f)
            self.assertIsNone(_detect_prequantized(tmp))

    def _load_fake_zimage(self, tmp: str, **arg_overrides):
        from diffusers import AutoencoderKL
        from model.bases import TRAIN_BASE_SPECS
        import transformers

        spec = TRAIN_BASE_SPECS["zimage"]
        args = base_args(model_id=tmp, **arg_overrides)
        fake_te = _FakeTextEncoder()
        fake_vae = _FakeVae()
        fake_vae.config.block_out_channels = (128, 256)
        class _FakeTok:
            pass
        fake_tok = _FakeTok()

        with mock.patch.object(AutoencoderKL, "from_pretrained", return_value=fake_vae), \
             mock.patch.object(transformers.AutoTokenizer, "from_pretrained", return_value=fake_tok), \
             mock.patch.object(transformers.AutoModel, "from_pretrained", return_value=fake_te) as te_mock:
            model = load_diffusers_model(args, spec)
        return model, te_mock

    def test_prequant_dense_bf16_strict_load_and_finite_forward(self):
        with tempfile.TemporaryDirectory() as tmp:
            _make_prequant_zimage_repo(tmp)
            model, te_mock = self._load_fake_zimage(tmp)

        self.assertEqual(model.components_quantized, {})
        self.assertFalse(model.is_kbit_prepared)
        self.assertEqual(te_mock.call_args.args[0], "Tongyi-MAI/Z-Image-Turbo")
        self.assertEqual(te_mock.call_args.kwargs["subfolder"], "text_encoder")
        self.assertEqual(te_mock.call_args.kwargs["dtype"], torch.bfloat16)

        self.assertFalse(any(p.is_meta for p in model.backbone.parameters()))
        self.assertFalse(any(b.is_meta for b in model.backbone.buffers()))
        x = [torch.randn(16, 1, 8, 8, dtype=torch.bfloat16)]
        t = torch.tensor([0.5], dtype=torch.bfloat16)
        cap = [torch.randn(4, 64, dtype=torch.bfloat16)]
        out = model.backbone(x, t, cap)[0][0]
        self.assertTrue(torch.isfinite(out).all())

    def test_prequant_torchao_int8_lora_and_te_fallback(self):
        from torchao.quantization import Int8Tensor
        from transformers import TorchAoConfig

        with tempfile.TemporaryDirectory() as tmp:
            _make_prequant_zimage_repo(tmp)
            model, te_mock = self._load_fake_zimage(
                tmp,
                backbone_quantization="torchao_int8",
                te_quantization="torchao_int8",
                lora=True,
                gradient_checkpointing=False,
            )

        self.assertEqual(
            model.components_quantized,
            {"transformer": "torchao_int8", "text_encoder": "torchao_int8"},
        )
        self.assertTrue(model.is_kbit_prepared)
        self.assertIsInstance(te_mock.call_args.kwargs["quantization_config"], TorchAoConfig)
        self.assertEqual(te_mock.call_args.kwargs["device_map"], "balanced")
        self.assertIsInstance(
            model.backbone.layers[0].attention.to_q.base_layer.weight,
            Int8Tensor,
        )

        x = [torch.randn(16, 1, 8, 8, dtype=torch.bfloat16, requires_grad=True)]
        t = torch.tensor([0.5], dtype=torch.bfloat16)
        cap = [torch.randn(4, 64, dtype=torch.bfloat16)]
        out = model.backbone(x, t, cap)[0][0]
        self.assertTrue(torch.isfinite(out).all())
        out.sum().backward()
        grads = [p.grad for p in model.backbone.parameters() if p.requires_grad and p.grad is not None]
        self.assertGreater(len(grads), 0)
        self.assertTrue(all(torch.isfinite(g).all() for g in grads))

    def test_prequant_rejects_bnb(self):
        with tempfile.TemporaryDirectory() as tmp:
            _make_prequant_zimage_repo(tmp)
            with self.assertRaises(ValueError) as ctx:
                self._load_fake_zimage(tmp, backbone_quantization="bnb_int4", lora=True)
        self.assertIn("mlx_affine", str(ctx.exception))
        self.assertIn("transformer", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
