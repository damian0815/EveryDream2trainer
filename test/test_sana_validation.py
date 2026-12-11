"""Unit and integration tests for SANA validation (EveryDreamValidator + train_sana.py)."""
import json
import os
import tempfile
import unittest
from argparse import Namespace
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch
import torch.nn as nn
from PIL import Image

from core.flow_match_model import TrainFlowMatchEulerDiscreteScheduler
from data.every_dream_validation import (
    EveryDreamValidator,
    ValidationDataset,
    ValidationStepResult,
    disable_multiplier_and_flip,
)
from data.image_train_item import ImageCaption, ImageSourceItem, ImageTrainItem, ResolutionOption
from data.video_train_item import VideoTrainItem
from model.bases import spec_for
from model.diffusers_training_model import DiffusersTrainingModel
from plugins.plugins import PluginRunner
from train_sana import (
    _build_sana_validator,
    _run_sana_validation,
    train_sana_loop,
)
from model.training_model import TrainingVariables


class _RecordingWriter:
    """Minimal SummaryWriter stand-in that records all logged scalars and histograms."""

    def __init__(self):
        self.scalars: list[tuple[str, float, int]] = []
        self.histograms: list[tuple[str, torch.Tensor, int]] = []

    def add_scalar(self, tag, scalar_value, global_step=0):
        self.scalars.append((tag, float(scalar_value), int(global_step)))

    def add_histogram(self, tag, values, global_step=0):
        self.histograms.append((tag, values, int(global_step)))

    def add_image(self, *args, **kwargs):
        pass

    def add_text(self, *args, **kwargs):
        pass

    def flush(self):
        pass

    def close(self):
        pass

    def scalar_tags(self) -> list[str]:
        return [tag for tag, _, _ in self.scalars]


class _TinyTransformer(nn.Module):
    def __init__(self, channels: int = 4, is_video: bool = False):
        super().__init__()
        self.is_video = is_video
        self.proj = nn.Conv3d(channels, channels, 1) if is_video else nn.Conv2d(channels, channels, 1)

    def forward(self, hidden_states, encoder_hidden_states, timestep, encoder_attention_mask):
        return SimpleNamespace(sample=self.proj(hidden_states))


class _TinyVAE(nn.Module):
    def __init__(self, channels: int = 4, is_video: bool = False):
        super().__init__()
        self.is_video = is_video
        self.param = nn.Parameter(torch.zeros(1))
        if is_video:
            self.config = SimpleNamespace(
                z_dim=channels,
                latents_mean=[0.0] * channels,
                latents_std=[1.0] * channels,
            )
            self.conv = nn.Conv3d(3, channels, kernel_size=1)
        else:
            self.config = SimpleNamespace(scaling_factor=0.41407)
            self.conv = nn.Conv2d(3, channels, kernel_size=1)

    def encode(self, x):
        z = self.conv(x)
        if self.is_video:
            dist = SimpleNamespace(mode=lambda: z, sample=lambda: z)
            return SimpleNamespace(latent_dist=dist)
        return SimpleNamespace(latent=z)


class _TinyTextEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.param = nn.Parameter(torch.zeros(1))


class _FakeTokenizer:
    model_max_length = 300


def _make_sana_model(is_video: bool = False) -> DiffusersTrainingModel:
    spec = spec_for("sana-video" if is_video else "sana")
    scheduler = TrainFlowMatchEulerDiscreteScheduler(num_train_timesteps=1000)
    model = DiffusersTrainingModel(
        spec=spec,
        backbone=_TinyTransformer(channels=4, is_video=is_video),
        text_encoder=_TinyTextEncoder(),
        tokenizer=_FakeTokenizer(),
        vae=_TinyVAE(channels=4, is_video=is_video),
        noise_scheduler=scheduler,
        model_id="test/sana",
    )
    model.transformer.train()
    model.text_encoder.eval()
    return model


def _make_val_args(val_config_path: str | None = None, is_video: bool = False) -> Namespace:
    return Namespace(
        validation_config=val_config_path,
        no_initial_validation=False,
        batch_size=2,
        forward_slice_size=[2],
        max_backward_slice_size=[2],
        resolution=[64],
        is_video=is_video,
        default_motion_score=30,
        timestep_start=0,
        timestep_end=1000,
        offload_text_encoder=False,
        offload_vae=False,
        sana_video_latent_norm="wan",
        sana_latent_sample="mode" if is_video else "sample",
        max_epochs=1,
        max_steps=None,
        log_step=100,
        log_step_optimizer=100,
        save_every=1000,
        save_every_n_epochs=None,
        save_ckpts_from_n_epochs=0,
        save_optimizer=False,
        lora=False,
        project_name="test-sana",
        data_root=".",
        debug_save_memory_snapshots=False,
        param_drift_every=0,
        initial_batch_size=2,
        final_batch_size=2,
        optimizer_batch_size=2,
        batch_size_curriculum_alpha=0.0,
    )


def _fake_encode_prompts(tokenizer, text_encoder, prompts, device, **kwargs):
    n = len(prompts)
    y = torch.ones((n, 4, 8), device=device, dtype=kwargs.get("dtype", torch.float32))
    mask = torch.ones((n, 4), device=device, dtype=torch.bool)
    return y, mask


class TestDisableMultiplierAndFlip(unittest.TestCase):
    def test_preserves_image_vae_resize_factor_and_target_wh(self):
        caption = ImageCaption("a cat", 1.0, [], [], 256, False)
        item = ImageTrainItem(
            image=None,
            caption=caption,
            aspects=[(64, 64)],
            pathname="/tmp/cat.png",
            flip_p=0.5,
            multiplier=3.0,
            vae_resize_factor=32,
        )
        item.target_wh = (64, 64)

        cleaned = list(disable_multiplier_and_flip([item]))
        self.assertEqual(len(cleaned), 1)
        self.assertIsInstance(cleaned[0], ImageTrainItem)
        self.assertEqual(cleaned[0].vae_resize_factor, 32)
        self.assertEqual(cleaned[0].target_wh, (64, 64))
        self.assertEqual(cleaned[0].multiplier, 1)
        self.assertEqual(cleaned[0].flip.p, 0.0)
        # Original item must not be mutated
        self.assertEqual(item.multiplier, 3.0)
        self.assertEqual(item.flip.p, 0.5)

    def test_preserves_video_train_item_type(self):
        caption = ImageCaption("a video", 1.0, [], [], 256, False)
        vitem = VideoTrainItem(
            pathname="/tmp/clip.mp4",
            caption=caption,
            target_wh=(64, 64),
            flip_p=0.5,
            multiplier=2.5,
        )

        cleaned = list(disable_multiplier_and_flip([vitem]))
        self.assertEqual(len(cleaned), 1)
        self.assertIsInstance(cleaned[0], VideoTrainItem)
        self.assertEqual(cleaned[0].multiplier, 1)
        self.assertEqual(cleaned[0].flip_p, 0.0)
        self.assertEqual(cleaned[0].target_wh, (64, 64))


class TestSanaValidation(unittest.TestCase):
    def _create_temp_images_and_config(self, tmpdir: str, n_images: int = 6):
        source_items = []
        for idx in range(n_images):
            path = os.path.join(tmpdir, f"img_{idx:02d}.png")
            Image.new("RGB", (64, 64), color=(idx * 30, 100, 150)).save(path)
            caption = ImageCaption(f"caption {idx}", 1.0, [], [], 256, False)
            train_item = ImageTrainItem(
                image=None,
                caption=caption,
                aspects=[(64, 64)],
                pathname=path,
                flip_p=0.5,
                multiplier=1.0,
                vae_resize_factor=32,
            )
            train_item.image_size = (64, 64)
            source = ImageSourceItem(
                item=train_item,
                resolution_options={
                    64: ResolutionOption(
                        resolution=64,
                        target_wh=[64, 64],
                        unnormalised_weight=1.0,
                        is_feasible=True,
                    ),
                },
                uid=f"src_{idx:02d}",
            )
            source_items.append(source)

        val_cfg_path = os.path.join(tmpdir, "val.json")
        with open(val_cfg_path, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "batch_size": 2,
                    "every_n_epochs": 1,
                    "seed": 123,
                    "validate_training": True,
                    "val_split_mode": "automatic",
                    "auto_split_proportion": 0.34,
                },
                f,
            )
        return source_items, val_cfg_path

    def test_build_sana_validator_none_when_disabled(self):
        args = _make_val_args(val_config_path=None)
        model = _make_sana_model()
        writer = _RecordingWriter()
        items = ["sentinel"]
        validator, remaining = _build_sana_validator(args, items, model, writer)
        self.assertIsNone(validator)
        self.assertEqual(remaining, items)

    @patch("train_sana.encode_prompts", side_effect=_fake_encode_prompts)
    def test_sana_image_validation_logs_val_scalars_and_is_deterministic(self, _mock_encode):
        with tempfile.TemporaryDirectory() as tmpdir:
            source_items, val_cfg_path = self._create_temp_images_and_config(tmpdir, n_images=6)
            args = _make_val_args(val_config_path=val_cfg_path)
            model = _make_sana_model(is_video=False)
            writer = _RecordingWriter()
            sample_gen = MagicMock()

            validator, remaining = _build_sana_validator(args, source_items, model, writer)
            self.assertIsNotNone(validator)
            self.assertEqual(validator.vae_resize_factor, 32)
            # 34% of 6 -> ceil(2.04) = 3 stolen for validation, 3 remaining for training
            self.assertEqual(len(remaining), 3)
            self.assertEqual(len(validator.validation_datasets), 1)

            self.assertTrue(model.transformer.training)
            _run_sana_validation(
                validator=validator,
                model=model,
                global_step=0,
                args=args,
                device=torch.device("cpu"),
                sample_generator=sample_gen,
                context_label="initial validation step",
            )
            # Training mode must be restored after validation
            self.assertTrue(model.transformer.training)

            tags = writer.scalar_tags()
            self.assertIn("val/val", tags)
            self.assertIn("val/val_bias", tags)
            self.assertIn("val/val_variance", tags)
            self.assertTrue(any(tag == "val/val_residuals_by_t" for tag, _, _ in writer.histograms))

            first_val = [v for tag, v, _ in writer.scalars if tag == "val/val"][0]

            # Running validation again with unchanged weights must be deterministic
            _run_sana_validation(
                validator=validator,
                model=model,
                global_step=10,
                args=args,
                device=torch.device("cpu"),
                sample_generator=sample_gen,
                context_label="step 10",
            )
            second_val = [v for tag, v, gs in writer.scalars if tag == "val/val" and gs == 10][0]
            self.assertAlmostEqual(first_val, second_val, places=6)

    @patch("train_sana.encode_prompts", side_effect=_fake_encode_prompts)
    def test_sana_video_5d_validation_reduces_residuals_cleanly(self, _mock_encode):
        args = _make_val_args(val_config_path=None, is_video=True)
        model = _make_sana_model(is_video=True)
        writer = _RecordingWriter()
        sample_gen = MagicMock()

        validator = EveryDreamValidator(
            val_config_path=None,
            default_batch_size=2,
            resolution=64,
            log_writer=writer,
            vae_resize_factor=32,
        )
        fake_video_batch = {
            "image": torch.randn(2, 3, 5, 16, 16),  # (B, C, F, H, W)
            "captions": {"default": ["a video caption", "another video caption"]},
        }
        validator.validation_datasets = [
            ValidationDataset(name="val", dataloader=[fake_video_batch])
        ]

        _run_sana_validation(
            validator=validator,
            model=model,
            global_step=5,
            args=args,
            device=torch.device("cpu"),
            sample_generator=sample_gen,
            context_label="video step 5",
        )

        self.assertIn("val/val", writer.scalar_tags())
        self.assertIn("val/val_bias", writer.scalar_tags())
        self.assertIn("val/val_variance", writer.scalar_tags())
        self.assertTrue(model.transformer.training)

    @patch("train_sana.save_sana_model")
    @patch("train_sana.train_sana_step")
    @patch("train_sana.encode_prompts", side_effect=_fake_encode_prompts)
    def test_train_sana_loop_triggers_validation_at_scheduled_step(
        self, _mock_encode, _mock_train_step, _mock_save
    ):
        with tempfile.TemporaryDirectory() as tmpdir:
            source_items, val_cfg_path = self._create_temp_images_and_config(tmpdir, n_images=6)
            args = _make_val_args(val_config_path=val_cfg_path)
            model = _make_sana_model(is_video=False)
            writer = _RecordingWriter()

            validator, _ = _build_sana_validator(args, source_items, model, writer)

            fake_batches = [
                {"image": torch.zeros(2, 3, 64, 64), "captions": {"default": ["a", "b"]}},
                {"image": torch.zeros(2, 3, 64, 64), "captions": {"default": ["c", "d"]}},
            ]
            fake_dataset = MagicMock()
            fake_optimizer = MagicMock()
            fake_sample_gen = MagicMock()
            fake_sample_gen.should_generate_samples.return_value = False
            fake_sample_gen.generate_end_samples = False

            tv = TrainingVariables()
            tv.setup_default_slice_sizes(args)

            train_sana_loop(
                model=model,
                ed_optimizer=fake_optimizer,
                tv=tv,
                dataset=fake_dataset,
                data_loader=fake_batches,
                log_writer=writer,
                device=torch.device("cpu"),
                args=args,
                sample_generator=fake_sample_gen,
                logdir=tmpdir,
                plugin_runner=PluginRunner(),
                validator=validator,
            )

            # With every_n_epochs=1 and 2 steps in epoch 0, validation runs at step index 1 (global_step=1)
            val_entries = [(gs, v) for tag, v, gs in writer.scalars if tag == "val/val"]
            self.assertEqual(len(val_entries), 1)
            self.assertEqual(val_entries[0][0], 1)

    @patch("data.every_dream_validation.get_text_conditioning")
    def test_default_sd_conditioning_path_preserved(self, mock_get_text_cond):
        mock_get_text_cond.return_value = (torch.zeros(2, 4, 8), None, None, None)
        writer = _RecordingWriter()
        validator = EveryDreamValidator(
            val_config_path=None,
            default_batch_size=2,
            resolution=64,
            log_writer=writer,
        )
        fake_batch = {
            "image": torch.zeros(2, 3, 64, 64),
            "captions": {"default": ["hello", "world"]},
        }
        validator.validation_datasets = [ValidationDataset(name="val", dataloader=[fake_batch])]

        sd_model = MagicMock()
        sd_model.is_sdxl = False
        sd_model.device = torch.device("cpu")
        sd_model.unet.training = True
        sd_model.text_encoder.training = False
        sd_model.noise_scheduler.config.num_train_timesteps = 1000

        def fake_pred_fn(image, conditioning):
            pred = torch.zeros(2, 4, 8, 8)
            target = torch.ones(2, 4, 8, 8)
            return ValidationStepResult(
                model_pred=pred,
                target=target,
                timesteps=torch.tensor([500, 500]),
                noisy_latents=torch.zeros(2, 4, 8, 8),
            )

        validator.do_validation(
            model=sd_model,
            global_step=3,
            get_model_prediction_and_target_callable=fake_pred_fn,
        )

        mock_get_text_cond.assert_called_once()
        val_entries = [(gs, v) for tag, v, gs in writer.scalars if tag == "val/val"]
        self.assertEqual(len(val_entries), 1)
        self.assertAlmostEqual(val_entries[0][1], 1.0, places=5)


if __name__ == "__main__":
    unittest.main()
