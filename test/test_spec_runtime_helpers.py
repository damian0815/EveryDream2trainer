"""
Unit tests for the spec-driven runtime helpers (bd EveryDream2trainer-s6t.4):

- utils/model_offload.py: modern (spec) branch never double-moves the aliased
  backbone, never .to()s dispatched/QLoRA modules, never overwrites dtypes on
  reload, honors the k-bit gradient-checkpointing ownership rule; legacy
  (spec=None) keeps the historical SD/SDXL path.
- core/sample_generation.py: guard modules from spec.backbone_attr, VAE tiling
  driven by spec.default_vae_tiling, disable_training_adapter() entered/exited
  around sampling, no SD-only flow-match kwargs on the modern path.
- model/training_model.py: find_last_checkpoint/find_last_lora honoring
  spec.checkpoint_markers / spec.lora_markers.

CPU only, zero downloads.
"""
import os
import tempfile
import unittest
from argparse import Namespace
from types import SimpleNamespace

import torch
import torch.nn as nn

from model.bases import TRAIN_BASE_SPECS
from model.diffusers_training_model import DiffusersTrainingModel
from model.training_model import find_last_checkpoint, find_last_lora
from utils.model_offload import unload_model_for_pause, reload_model_for_resume

import core.sample_generation as csg


class MockModule(nn.Module):
    """Tiny module recording .to() / .enable_gradient_checkpointing() calls."""
    def __init__(self, has_tiling=False):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(2))
        self.to_calls = []
        self.gc_calls = 0
        self.adapter_calls = []
        self.has_tiling = has_tiling
        if has_tiling:
            self.use_tiling = False
            self.tiling_calls = []

    def to(self, *args, **kwargs):
        self.to_calls.append((args, kwargs))
        return super().to(*args, **kwargs)

    def enable_gradient_checkpointing(self):
        self.gc_calls += 1

    def set_adapters(self, names):
        self.adapter_calls.append(list(names))

    def enable_tiling(self):
        self.tiling_calls.append("enable")
        self.use_tiling = True

    def disable_tiling(self):
        self.tiling_calls.append("disable")
        self.use_tiling = False


class MockTextEncoder(MockModule):
    def __init__(self):
        super().__init__()
        self.gce_calls = 0

    def gradient_checkpointing_enable(self):
        self.gce_calls += 1


def _modern_model(spec=None, dispatched=False, kbit=False):
    spec = spec or TRAIN_BASE_SPECS["sana"]
    backbone = MockModule()
    if dispatched:
        backbone._hf_hook = object()   # accelerate dispatch marker
    model = DiffusersTrainingModel(
        spec=spec,
        backbone=backbone,
        text_encoder=MockTextEncoder(),
        tokenizer=object(),
        vae=MockModule(),
        noise_scheduler=SimpleNamespace(config={}),
        model_id="test/model",
    )
    model.is_kbit_prepared = kbit
    return model



class TestOffloadModernBranch(unittest.TestCase):
    def test_backbone_moved_exactly_once_per_direction(self):
        model = _modern_model()
        unload_model_for_pause(model)
        # unet/transformer aliasing must not double-move the backbone
        self.assertEqual(len(model.backbone.to_calls), 1)
        reload_model_for_resume(model, torch.device("cpu"), train_dtype=torch.float16,
                                vae_dtype=torch.float32)
        self.assertEqual(len(model.backbone.to_calls), 2)

    def test_reload_preserves_component_dtypes(self):
        model = _modern_model()
        original_dtype = model.backbone.weight.dtype
        reload_model_for_resume(model, torch.device("cpu"),
                                train_dtype=torch.float16, vae_dtype=torch.float32)
        # no dtype kwarg was passed at all
        for _, kwargs in model.backbone.to_calls:
            self.assertNotIn("dtype", kwargs)
        for _, kwargs in model.vae.to_calls:
            self.assertNotIn("dtype", kwargs)
        self.assertEqual(model.backbone.weight.dtype, original_dtype)

    def test_dispatched_modules_never_moved(self):
        model = _modern_model(dispatched=True)
        unload_model_for_pause(model)
        reload_model_for_resume(model, torch.device("cpu"))
        self.assertEqual(model.backbone.to_calls, [])

    def test_ema_and_self_flow_offloaded(self):
        model = _modern_model()
        model.backbone_ema = MockModule()
        model.self_flow_proj_head = MockModule()
        unload_model_for_pause(model)
        self.assertEqual(len(model.backbone_ema.to_calls), 1)
        self.assertEqual(len(model.self_flow_proj_head.to_calls), 1)
        reload_model_for_resume(model, torch.device("cpu"))
        self.assertEqual(len(model.backbone_ema.to_calls), 2)

    def test_gradient_checkpointing_skipped_for_kbit(self):
        args = Namespace(gradient_checkpointing=True)
        model = _modern_model(kbit=True)
        reload_model_for_resume(model, torch.device("cpu"), args=args)
        self.assertEqual(model.backbone.gc_calls, 0,
                         "peft.prepare_model_for_kbit_training owns GC for QLoRA")

        model = _modern_model(kbit=False)
        reload_model_for_resume(model, torch.device("cpu"), args=args)
        self.assertEqual(model.backbone.gc_calls, 1)

    def test_te_checkpointing_only_when_teachable(self):
        args = Namespace(gradient_checkpointing=True)
        model = _modern_model()  # sana caps: te_trainable=False
        reload_model_for_resume(model, torch.device("cpu"), args=args)
        self.assertEqual(model.text_encoder.gce_calls, 0)

        import dataclasses
        caps = dataclasses.replace(TRAIN_BASE_SPECS["sana"].capabilities, te_trainable=True)
        spec = dataclasses.replace(TRAIN_BASE_SPECS["sana"], capabilities=caps)
        model = _modern_model(spec=spec)
        reload_model_for_resume(model, torch.device("cpu"), args=args)
        self.assertEqual(model.text_encoder.gce_calls, 1)


class TestOffloadLegacyBranch(unittest.TestCase):
    def _legacy_model(self):
        class Legacy:  # TrainingModel-shaped, no spec attribute
            pass
        m = Legacy()
        m.unet = MockModule()
        m.text_encoder = MockTextEncoder()
        m.text_encoder_2 = None
        m.vae = MockModule()
        m.unet_ema = None
        m.text_encoder_ema = None
        m.text_encoder_2_ema = None
        m.clip_model = None
        m.clip_processor = None
        return m

    def test_legacy_unet_uses_train_dtype_on_reload(self):
        model = self._legacy_model()
        device = torch.device("cpu")
        reload_model_for_resume(model, device, train_dtype=torch.bfloat16,
                                vae_dtype=torch.float32,
                                args=Namespace(gradient_checkpointing=False))
        self.assertTrue(any(kw.get("dtype") is torch.bfloat16
                            for _, kw in model.unet.to_calls))
        self.assertTrue(any(kw.get("dtype") is torch.float32
                            for _, kw in model.vae.to_calls))

    def test_legacy_gc_reapplies_on_unet(self):
        model = self._legacy_model()
        reload_model_for_resume(model, torch.device("cpu"),
                                args=Namespace(gradient_checkpointing=True))
        self.assertEqual(model.unet.gc_calls, 1)
        self.assertEqual(model.text_encoder.gce_calls, 1)


# ---------------------------------------------------------------------------
# core/sample_generation.py dispatch
# ---------------------------------------------------------------------------

class MockPipe:
    def __init__(self, with_vae=True):
        self.vae = MockModule(has_tiling=True) if with_vae else None
        self.to_calls = 0

    def to(self, device):
        self.to_calls += 1
        return self


class MockSampleGenerator:
    def __init__(self):
        self.create_calls = []
        self.generate_calls = []
        self.pipe = MockPipe()
        self.external_batch_requests = []
        self.external_gen_enabled = False
        self.external_gen_base_url = None
        self.offload_model_for_external_gen = False
        self.reload_config_called = 0

    def reload_config(self):
        self.reload_config_called += 1

    def update_random_captions(self, caps):
        pass

    def create_inference_pipe(self, model_being_trained, diffusers_scheduler_config,
                              flow_match_shift=1, flow_match_shift_dynamic=False,
                              use_ema=False):
        self.create_calls.append({"flow_match_shift": flow_match_shift,
                                  "flow_match_shift_dynamic": flow_match_shift_dynamic,
                                  "use_ema": use_ema})
        return self.pipe

    def generate_samples(self, pipe, global_step, **kwargs):
        self.generate_calls.append(kwargs)


def _sg_args():
    return Namespace(flow_match_shift=2.0, flow_match_shift_dynamic=True,
                     project_name="proj", ema_decay_rate=None,
                     ema_strength_target=None, ema_sample_nonema_model=True,
                     ema_sample_ema_model=False)


class TestSampleGenerationSpecDriven(unittest.TestCase):
    def _run(self, model, spec_caps=None, tiling=None):
        sg = MockSampleGenerator()
        guards_seen = {}
        real_guard = csg.inference_guard

        def spy_guard(*modules):
            guards_seen["modules"] = list(modules)
            return real_guard(*modules)

        csg.inference_guard = spy_guard
        try:
            csg.generate_samples(
                model=model, sample_generator=sg, global_step=5, batch=None,
                args=_sg_args(), device=torch.device("cpu"), log_folder="lf",
                log_time=None, train_dtype=None, vae_dtype=None,
            )
        finally:
            csg.inference_guard = real_guard
        return sg, guards_seen

    def test_guard_modules_from_backbone_attr(self):
        model = _modern_model()
        _, guards = self._run(model)
        self.assertEqual(guards["modules"], [model.backbone])

    def test_guard_modules_include_text_encoder_when_trainable(self):
        import dataclasses
        caps = dataclasses.replace(TRAIN_BASE_SPECS["sana"].capabilities, te_trainable=True)
        model = _modern_model(spec=dataclasses.replace(TRAIN_BASE_SPECS["sana"],
                                                       capabilities=caps))
        _, guards = self._run(model)
        self.assertEqual(guards["modules"], [model.backbone, model.text_encoder])

    def test_no_flow_match_kwargs_and_no_bulk_to(self):
        model = _modern_model()
        sg, _ = self._run(model)
        self.assertEqual(sg.create_calls,
                         [{"flow_match_shift": 1, "flow_match_shift_dynamic": False,
                           "use_ema": False}])
        self.assertEqual(sg.pipe.to_calls, 0)

    def test_vae_tiling_driven_by_spec_and_restored(self):
        model = _modern_model()
        sg, _ = self._run(model)
        self.assertEqual(sg.pipe.vae.tiling_calls, ["enable", "disable"])
        self.assertFalse(sg.pipe.vae.use_tiling)  # state restored

        import dataclasses
        no_tile = dataclasses.replace(TRAIN_BASE_SPECS["sana"], default_vae_tiling=False)
        model = _modern_model(spec=no_tile)
        sg, _ = self._run(model)
        self.assertEqual(sg.pipe.vae.tiling_calls, [])

    def test_training_adapter_disabled_around_sampling(self):
        model = _modern_model()
        model.has_training_adapter = True
        sg, _ = self._run(model)
        # set_adapters(['default']) before sampling, both back after
        self.assertEqual(model.backbone.adapter_calls,
                         [["default"], ["training_adapter", "default"]])
        self.assertEqual(len(sg.generate_calls), 1)

    def test_no_adapter_calls_without_training_adapter(self):
        model = _modern_model()
        self._run(model)
        self.assertEqual(model.backbone.adapter_calls, [])

    def test_legacy_model_keeps_flow_kwargs_and_to(self):
        class Legacy:
            pass
        model = Legacy()
        model.unet = MockModule()
        model.text_encoder = MockTextEncoder()
        model.text_encoder_2 = None
        model.lora_ema = None
        model.ema_working_dir = None
        model.noise_scheduler = SimpleNamespace(config={})
        sg, guards = self._run(model)
        self.assertEqual(guards["modules"], [model.unet, model.text_encoder])
        self.assertEqual(sg.create_calls[0]["flow_match_shift"], 2.0)
        self.assertEqual(sg.create_calls[0]["flow_match_shift_dynamic"], True)
        self.assertEqual(sg.pipe.to_calls, 1)
        self.assertEqual(sg.generate_calls[0]["project_name"], "proj")


# ---------------------------------------------------------------------------
# find_last_checkpoint / find_last_lora spec markers
# ---------------------------------------------------------------------------

def _touch_dir(path, files, mtime):
    os.makedirs(path, exist_ok=True)
    for f in files:
        fp = os.path.join(path, f)
        with open(fp, "w") as fh:
            fh.write("x")
        os.utime(fp, (mtime, mtime))


class TestSpecMarkers(unittest.TestCase):
    def test_find_last_checkpoint_honors_spec_markers(self):
        sana = TRAIN_BASE_SPECS["sana"]  # checkpoint_markers=('model_id.txt',)
        with tempfile.TemporaryDirectory() as root:
            older_id = os.path.join(root, "ckpt_id")
            newer_index = os.path.join(root, "ckpt_index")
            _touch_dir(older_id, ["model_id.txt"], mtime=1_600_000_000)
            _touch_dir(newer_index, ["model_index.json"], mtime=1_700_000_000)

            # default (no spec): newest marker dir of either kind wins
            self.assertEqual(find_last_checkpoint(root), newer_index)
            # spec-driven: only model_id.txt counts, so the older dir is "last"
            self.assertEqual(find_last_checkpoint(root, spec=sana), older_id)
            # explicit markers still override the spec
            self.assertEqual(
                find_last_checkpoint(root, spec=sana, markers=("model_index.json",)),
                newer_index)

    def test_find_last_lora_honors_spec_markers(self):
        sana = TRAIN_BASE_SPECS["sana"]  # lora_markers has the safetensors name
        with tempfile.TemporaryDirectory() as root:
            peft_lora = os.path.join(root, "lora_peft")
            diffusers_lora = os.path.join(root, "lora_diffusers")
            _touch_dir(peft_lora, ["adapter_config.json"], mtime=1_700_000_000)
            _touch_dir(diffusers_lora, ["pytorch_lora_weights.safetensors",
                                        "model_id.txt"], mtime=1_600_000_000)

            # legacy default markers find the PEFT-config dir
            self.assertEqual(find_last_lora(root), peft_lora)
            # spec markers target the diffusers save layout
            self.assertEqual(find_last_lora(root, spec=sana), diffusers_lora)


if __name__ == "__main__":
    unittest.main()
