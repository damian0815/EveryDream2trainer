"""
Unit tests for model/bases.py (TrainBaseSpec registry) and
model/dtype_utils.py (resolve_dtype).

Zero downloads, no GPU: detection is exercised against tempfile pipeline dirs
and plain repo-id strings only.
"""
import ast
import json
import os
import tempfile
import unittest
from dataclasses import FrozenInstanceError

import torch

from model.bases import (
    TRAIN_BASE_SPECS,
    TrainBaseSpec,
    TrainCapabilities,
    all_base_specs,
    detect_base,
    spec_for,
)
from model.dtype_utils import resolve_dtype


def _make_pipe_dir(root, name, class_name=None):
    """Create a local pipeline dir with an optional model_index.json."""
    path = os.path.join(root, name)
    os.makedirs(path)
    if class_name is not None:
        with open(os.path.join(path, "model_index.json"), "w") as f:
            json.dump({"_class_name": class_name}, f)
    return path


BASE_CAPS = TrainCapabilities(
    lora_trainable=True, te_trainable=False, flow_matching=True,
    self_flow_ok=False, dpo_ok=False, teacher_distill_ok=False,
    quantization_infer=False, quantization_trainable=False,
)


def _synthetic_spec(base_id, **overrides):
    kwargs = dict(
        id=base_id,
        label=base_id,
        pipeline_class=f"{base_id.title().replace(' ', '')}Pipeline",
        backbone_class="FakeTransformer",
        vae_class="FakeVAE",
        dtype_policy="bfloat16",
        quantize_infer=(),
        quantize_trainable=(),
        resolution_step=16,
        latent_channels=16,
        latent_norm_kind="scaling_factor",
        default_latent_sample="sample",
        conditioning_kind="fake",
        default_max_sequence_length=77,
        forward_adapter="generic_transformer",
        lora_targets={"backbone": ("to_q", "to_k")},
        capabilities=BASE_CAPS,
    )
    kwargs.update(overrides)
    return TrainBaseSpec(**kwargs)


class TestRegistryOrdering(unittest.TestCase):
    def test_sana_video_precedes_sana(self):
        ids = list(TRAIN_BASE_SPECS)
        self.assertLess(ids.index("sana-video"), ids.index("sana"))

    def test_all_base_specs_matches_registry(self):
        self.assertEqual([s.id for s in all_base_specs()], list(TRAIN_BASE_SPECS))

    def test_specs_are_frozen(self):
        spec = spec_for("sana")
        with self.assertRaises(FrozenInstanceError):
            spec.resolution_step = 16  # pylint: disable=no-member

    def test_capabilities_defaults(self):
        caps = TrainCapabilities(
            lora_trainable=True, te_trainable=True, flow_matching=True,
            self_flow_ok=True, dpo_ok=True, teacher_distill_ok=True,
            quantization_infer=True,
        )
        self.assertFalse(caps.quantization_trainable)


class TestSanaParity(unittest.TestCase):
    """Pin the s78 SANA-video parity knobs and current-codebase values so a
    careless spec edit fails loudly here, not in a training run."""

    def test_sana_image_values(self):
        spec = spec_for("sana")
        self.assertEqual(spec.pipeline_class, "SanaPipeline")
        self.assertEqual(spec.backbone_class, "SanaTransformer2DModel")
        self.assertEqual(spec.vae_class, "AutoencoderDC")
        self.assertFalse(spec.is_video)
        self.assertEqual(spec.resolution_step, 32)       # was hardcoded vae_resize_factor=32
        self.assertEqual(spec.latent_channels, 32)       # dc-ae-f32c32
        self.assertEqual(spec.latent_norm_kind, "scaling_factor")
        self.assertEqual(spec.default_latent_sample, "sample")
        self.assertIsNone(spec.default_flow_shift)
        self.assertTrue(spec.capabilities.self_flow_ok)
        self.assertEqual(spec.quantize_infer, ("text_encoder",))
        self.assertEqual(spec.quantize_trainable, ())
        self.assertFalse(spec.capabilities.quantization_trainable)

    def test_sana_video_values(self):
        spec = spec_for("sana-video")
        self.assertEqual(spec.pipeline_class, "SanaVideoPipeline")
        self.assertEqual(spec.backbone_class, "SanaVideoTransformer3DModel")
        self.assertEqual(spec.vae_class, "AutoencoderKLWan")
        self.assertTrue(spec.is_video)
        self.assertEqual(spec.latent_channels, 16)       # Wan z_dim
        self.assertEqual(spec.latent_norm_kind, "wan_channel_norm")
        self.assertEqual(spec.default_latent_sample, "mode")
        self.assertEqual(spec.default_flow_shift, 3.0)   # s78 official parity
        self.assertEqual(spec.resolution_step, 32)
        self.assertFalse(spec.capabilities.quantization_trainable)

    def test_never_quantize_vae(self):
        for spec in all_base_specs():
            self.assertNotIn("vae", spec.quantize_infer)
            self.assertNotIn("vae", spec.quantize_trainable)

    def test_no_trust_remote_code_field(self):
        # trust_remote_code is a loader CLI opt-in, never spec data.
        self.assertFalse(any(
            "trust" in f for f in TrainBaseSpec.__dataclass_fields__
        ))


class TestSpecFor(unittest.TestCase):
    def test_known_ids(self):
        self.assertIs(spec_for("sana"), TRAIN_BASE_SPECS["sana"])

    def test_unknown_id_raises_keyerror_listing_bases(self):
        with self.assertRaises(KeyError) as ctx:
            spec_for("flux")
        message = str(ctx.exception)
        self.assertIn("sana", message)
        self.assertIn("sana-video", message)


class TestDetectBase(unittest.TestCase):
    def test_explicit_base_short_circuits(self):
        spec = detect_base("Efficient-Large-Model/SANA_Video_2B_480p_diffusers",
                           explicit_base="sana")
        self.assertEqual(spec.id, "sana")

    def test_explicit_unknown_base_raises_keyerror(self):
        with self.assertRaises(KeyError):
            detect_base("anything", explicit_base="flux")

    def test_repo_id_name_detection(self):
        self.assertEqual(
            detect_base("Efficient-Large-Model/SANA_Video_2B_480p_diffusers").id,
            "sana-video",
        )
        self.assertEqual(
            detect_base("Efficient-Large-Model/SANA1.5_1.6B_1024px_diffusers").id,
            "sana",
        )
        self.assertEqual(
            detect_base("mit-han-lab/dc-ae-f32c32-sana-1.1-diffusers").id,
            "sana",
        )

    def test_name_cannot_be_swallowed_by_sana_pattern(self):
        # "sana-video" declares the more specific patterns and comes first;
        # a video repo name must never resolve to the image base.
        self.assertEqual(detect_base("Efficient-Large-Model/sana_video_t2v").id,
                         "sana-video")
        self.assertEqual(detect_base("Efficient-Large-Model/sanavideo-2b").id,
                         "sana-video")

    def test_class_beats_name(self):
        # Dir name says plain sana, model_index.json says SanaVideoPipeline.
        with tempfile.TemporaryDirectory() as root:
            path = _make_pipe_dir(root, "my-sana-experiment", "SanaVideoPipeline")
            self.assertEqual(detect_base(path).id, "sana-video")

    def test_file_signature_beats_class(self):
        specs = dict(TRAIN_BASE_SPECS)
        custom = _synthetic_spec(
            "custom",
            file_signatures=("pipeline_custom.py",),
            class_names=("SanaVideoPipeline",),   # would also win the class round
            name_patterns=(),
        )
        specs.update({"custom-video": custom})
        with tempfile.TemporaryDirectory() as root:
            path = _make_pipe_dir(root, "any-name", "SanaVideoPipeline")
            # Without the signature file, class detection finds sana-video.
            self.assertEqual(detect_base(path, specs=specs).id, "sana-video")
            with open(os.path.join(path, "pipeline_custom.py"), "w") as f:
                f.write("# remote code")
            # With it, file-signature detection wins over the class match.
            self.assertEqual(detect_base(path, specs=specs).id, "custom")

    def test_local_dir_without_index_falls_back_to_name(self):
        with tempfile.TemporaryDirectory() as root:
            path = _make_pipe_dir(root, "Efficient-Large-Model_SANA_Video_2B")
            self.assertEqual(detect_base(path).id, "sana-video")

    def test_is_video_hint_disambiguates(self):
        # A dir with no model_index.json whose name matches both bases'
        # patterns: the is_video=True hint must prefer the video spec even
        # when the video spec is declared AFTER the image one.
        specs = {
            "custom-image": _synthetic_spec(
                "custom-image",
                name_patterns=("custom-model",),
                file_signatures=("unique_image_marker.bin",),
            ),
            "custom-video": _synthetic_spec(
                "custom-video",
                name_patterns=("custom-model",),
                file_signatures=("unique_video_marker.bin",),
                is_video=True,
            ),
        }
        with tempfile.TemporaryDirectory() as root:
            path = _make_pipe_dir(root, "custom-model")
            self.assertEqual(detect_base(path, specs=specs).id, "custom-image")
            self.assertEqual(
                detect_base(path, is_video=True, specs=specs).id, "custom-video"
            )

    def test_unknown_model_id_raises_valueerror(self):
        with self.assertRaises(ValueError) as ctx:
            detect_base("someone/ComfyUI-random-checkpoint")
        self.assertIn("sana", str(ctx.exception))

    def test_empty_name_raises_valueerror(self):
        with self.assertRaises(ValueError):
            detect_base("")

    def test_broken_model_index_does_not_crash(self):
        with tempfile.TemporaryDirectory() as root:
            path = _make_pipe_dir(root, "Efficient-Large-Model_SANA1.5")
            with open(os.path.join(path, "model_index.json"), "w") as f:
                f.write("{not json")
            self.assertEqual(detect_base(path).id, "sana")


class TestBasesTorchFree(unittest.TestCase):
    """model/bases.py must stay importable without torch (unit-test/CLI speed):
    verified statically, since torch is legitimately imported elsewhere in the
    test process."""

    def test_no_torch_import_in_source(self):
        import model.bases as bases_module
        source = open(bases_module.__file__, encoding="utf-8").read()
        tree = ast.parse(source)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                names = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom):
                names = [node.module or ""]
            else:
                continue
            for name in names:
                root_pkg = name.split(".")[0]
                self.assertNotEqual(
                    root_pkg, "torch",
                    f"model/bases.py must not import torch (found {name!r})",
                )


class TestResolveDtype(unittest.TestCase):
    def test_scalar_names(self):
        self.assertIs(resolve_dtype("bfloat16"), torch.bfloat16)
        self.assertIs(resolve_dtype("float16"), torch.float16)
        self.assertIs(resolve_dtype("float32"), torch.float32)

    def test_per_module_dict(self):
        resolved = resolve_dtype({"default": "bfloat16", "vae": "float32"})
        self.assertEqual(
            resolved,
            {"default": torch.bfloat16, "vae": torch.float32},
        )

    def test_nested_dict(self):
        resolved = resolve_dtype({"sub": {"inner": "float16"}})
        self.assertEqual(resolved, {"sub": {"inner": torch.float16}})

    def test_unknown_name_raises_valueerror(self):
        with self.assertRaises(ValueError) as ctx:
            resolve_dtype("float8")
        self.assertIn("float8", str(ctx.exception))

    def test_unknown_name_in_dict_raises_valueerror(self):
        with self.assertRaises(ValueError):
            resolve_dtype({"default": "bfloat16", "vae": "banana16"})


if __name__ == "__main__":
    unittest.main()
