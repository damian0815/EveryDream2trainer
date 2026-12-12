"""CPU unit and integration tests for train_diffusers.py and the train_sana.py shim (bd s6t.5)."""
import copy
import os
import tempfile
import unittest
from argparse import Namespace
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch
import torch.nn as nn

from core.conditioning import ConditioningBatch
from core.flow_match_model import TrainFlowMatchEulerDiscreteScheduler
from core.log import LogData
from model.bases import TrainBaseSpec, TrainCapabilities, spec_for
from model.diffusers_training_model import DiffusersTrainingModel
from model.training_model import TrainingVariables
import train_diffusers
import train_sana
from utils.train_args import build_argparser


def _parse_diffusers(argv: list[str]) -> tuple[Namespace, TrainBaseSpec]:
    parser = build_argparser(description="test", require_resume_ckpt=False)
    train_diffusers._add_diffusers_args(parser)
    args = parser.parse_args(argv)
    return train_diffusers._setup_diffusers_args(args)


def _parse_sana(argv: list[str]) -> Namespace:
    parser = build_argparser(description="test", require_resume_ckpt=False)
    train_sana._add_sana_args(parser)
    args = parser.parse_args(argv)
    return train_sana._setup_sana_args(args)


class _TinyBackbone(nn.Module):
    """Minimal 4D/5D conv backbone with a diffusers-like forward signature."""

    def __init__(self, channels: int = 4, is_video: bool = False):
        super().__init__()
        self.dtype = torch.float32
        self.config = SimpleNamespace(patch_size=1)
        self.gc_enabled = False
        if is_video:
            self.conv = nn.Conv3d(channels, channels, kernel_size=1)
        else:
            self.conv = nn.Conv2d(channels, channels, kernel_size=1)

    def enable_gradient_checkpointing(self):
        self.gc_enabled = True

    def forward(self, hidden_states, encoder_hidden_states=None, timestep=None, encoder_attention_mask=None, **kwargs):
        out = self.conv(hidden_states.float()).to(hidden_states.dtype)
        return SimpleNamespace(sample=out)


class _TinyVAE(nn.Module):
    """Minimal VAE matching AutoencoderDC (image) or AutoencoderKLWan (video)."""

    def __init__(self, channels: int = 4, is_video: bool = False):
        super().__init__()
        self.is_video = is_video
        self.dummy = nn.Parameter(torch.zeros(1), requires_grad=False)
        if is_video:
            self.config = SimpleNamespace(
                z_dim=channels,
                latents_mean=[0.0] * channels,
                latents_std=[1.0] * channels,
            )
        else:
            self.config = SimpleNamespace(scaling_factor=0.5)

    def encode(self, x: torch.Tensor):
        if self.is_video:
            # (B, 3, F, H, W) -> (B, C, F, H//2, W//2)
            b, _, f, h, w = x.shape
            z = torch.zeros(b, self.config.z_dim, f, max(1, h // 2), max(1, w // 2), dtype=x.dtype, device=x.device)
            return SimpleNamespace(latent_dist=SimpleNamespace(mode=lambda: z, sample=lambda: z))
        b, _, h, w = x.shape
        z = torch.zeros(b, 4, max(1, h // 2), max(1, w // 2), dtype=x.dtype, device=x.device)
        return SimpleNamespace(latent=z)


class _DummyOptimizer:
    def __init__(self, params):
        self._params = list(params)
        self._opt = torch.optim.SGD(self._params, lr=1e-2)
        self.step_count = 0
        self.use_grad_scaler = False
        self.grad_scaler = None
        self.grad_norms = {}
        self.param_norms = {}

    def check_for_inf_or_nan(self, *args, **kwargs):
        return False

    def update_grad_scaler(self, *args, **kwargs):
        pass

    def get_unet_lr(self):
        return {"unet": 1e-2}

    def get_textenc_lr(self):
        return 0.0

    def get_scale(self):
        return 1.0

    def get_all_lr(self):
        return {"backbone": 1e-2}

    def get_last_lr(self):
        return {"backbone": 1e-2}

    def get_stats(self):
        return {}

    def get_log_dict(self):
        return {}

    def backward(self, loss):
        loss.backward()

    def step_optimizer(self, global_step, tv, log_data=None):
        self._opt.step()
        self._opt.zero_grad()
        self.step_count += 1
        tv.optimizer_step += 1
        tv.total_trained_samples_count += tv.backwarded_images_count
        tv.backwarded_images_count = 0

    def step(self, *args, **kwargs):
        self._opt.step()
        self.step_count += 1

    def zero_grad(self, *args, **kwargs):
        self._opt.zero_grad()

    def clip_grad_norm(self, *args, **kwargs):
        pass

    def step_and_zero_grad(self, *args, **kwargs):
        self.step()
        self.zero_grad()

    def notify_step(self):
        pass

    def flush_optimizer_logs(self, global_step):
        pass

    def get_lr(self):
        return [1e-2]

    def get_optimizer_lrs(self):
        return {"backbone": 1e-2}

    def state_dict(self):
        return self._opt.state_dict()


class _DummyWriter:
    def add_scalar(self, *args, **kwargs):
        pass

    def add_histogram(self, *args, **kwargs):
        pass

    def add_image(self, *args, **kwargs):
        pass

    def close(self):
        pass


class _DummySampleGenerator:
    generate_pretrain_samples = False
    generate_end_samples = False

    def on_epoch_start(self, *args, **kwargs):
        pass

    def should_generate_samples(self, *args, **kwargs):
        return False


def _make_synthetic_model(spec: TrainBaseSpec) -> DiffusersTrainingModel:
    backbone = _TinyBackbone(channels=4, is_video=spec.is_video)
    vae = _TinyVAE(channels=4, is_video=spec.is_video)
    scheduler = TrainFlowMatchEulerDiscreteScheduler(num_train_timesteps=100)
    if spec.default_flow_shift is not None:
        scheduler.set_training_shift(spec.default_flow_shift)
    return DiffusersTrainingModel(
        spec=spec,
        noise_scheduler=scheduler,
        text_encoder=nn.Linear(4, 4),
        tokenizer=SimpleNamespace(),
        backbone=backbone,
        vae=vae,
        model_id=f"dummy/{spec.id}",
        max_sequence_length=16,
    )


class TestDiffusersFeatureGates(unittest.TestCase):
    """Feature-gate rejection tests fail fast before model loading."""

    def test_backbone_quantization_without_lora_raises(self):
        with self.assertRaisesRegex(ValueError, "--backbone_quantization requires --lora"):
            _parse_diffusers([
                "--model_id", "Tongyi-MAI/Z-Image-Turbo",
                "--backbone_quantization", "int4",
            ])

    def test_training_adapter_without_lora_raises(self):
        with self.assertRaisesRegex(ValueError, "--training_adapter requires --lora"):
            _parse_diffusers([
                "--model_id", "Tongyi-MAI/Z-Image-Turbo",
                "--training_adapter", "ostris/zimage_turbo_training_adapter",
            ])

    def test_backbone_quantization_on_unsupported_spec_raises(self):
        with self.assertRaisesRegex(ValueError, "does not support trainable backbone quantization"):
            _parse_diffusers([
                "--model_id", "Efficient-Large-Model/SANA1.5_1.6B_1024px_diffusers",
                "--lora",
                "--backbone_quantization", "int4",
            ])

    def test_self_flow_on_unsupported_spec_raises(self):
        no_sf_spec = copy.deepcopy(spec_for("sana"))
        no_sf_spec = TrainBaseSpec(
            **{
                **no_sf_spec.__dict__,
                "capabilities": TrainCapabilities(
                    **{**no_sf_spec.capabilities.__dict__, "self_flow_ok": False}
                ),
            }
        )
        args = Namespace(
            lora=False,
            backbone_quantization="none",
            training_adapter=None,
            self_flow_p=0.5,
            dpo_p=0.0,
            teacher=None,
            te_quantization="none",
            is_video=False,
        )
        with self.assertRaisesRegex(ValueError, "does not support Self-Flow"):
            train_diffusers.validate_diffusers_feature_gates(args, no_sf_spec)

    def test_is_video_on_image_spec_raises(self):
        with self.assertRaisesRegex(ValueError, "is an image base"):
            _parse_diffusers([
                "--model_id", "Efficient-Large-Model/SANA1.5_1.6B_1024px_diffusers",
                "--base", "sana",
                "--is_video",
            ])


class TestQLoRASafety(unittest.TestCase):
    """QLoRA safety invariants: gradient checkpointing ownership and EMA."""

    def test_gradient_checkpointing_skipped_when_kbit_prepared(self):
        spec = spec_for("zimage")
        model = _make_synthetic_model(spec)
        model.is_kbit_prepared = True

        args, _ = _parse_diffusers([
            "--model_id", "Tongyi-MAI/Z-Image-Turbo",
            "--lora",
            "--backbone_quantization", "int4",
            "--gradient_checkpointing",
        ])
        with tempfile.TemporaryDirectory() as tmpdir, \
             patch("train_diffusers.load_diffusers_model", return_value=model):
            train_diffusers._load_and_prepare_model(args, spec, torch.device("cpu"), tmpdir)

        self.assertFalse(
            model.backbone.gc_enabled,
            "enable_gradient_checkpointing() must NOT be called when model.is_kbit_prepared is True",
        )

    def test_qlora_ema_uses_init_lora_ema_without_deepcopy(self):
        spec = spec_for("zimage")
        model = _make_synthetic_model(spec)
        model.is_kbit_prepared = True

        args, _ = _parse_diffusers([
            "--model_id", "Tongyi-MAI/Z-Image-Turbo",
            "--lora",
            "--backbone_quantization", "int4",
            "--ema_device", "cpu",
            "--ema_decay_rate", "0.999",
        ])
        with tempfile.TemporaryDirectory() as tmpdir, \
             patch("train_diffusers.init_lora_ema") as mock_lora_ema, \
             patch("train_diffusers.copy.deepcopy", side_effect=AssertionError("deepcopy must not be called for QLoRA")):
            train_diffusers._init_diffusers_ema(model, args, torch.device("cpu"), tmpdir)

        mock_lora_ema.assert_called_once()


class TestResolutionStepAndFlagTranslation(unittest.TestCase):
    """spec.resolution_step flows to data resolution; train_sana.py preserves s78 defaults."""

    def test_resolve_source_items_uses_spec_resolution_step(self):
        for base_id, expected_step in (("sana", 32), ("zimage", 16)):
            spec = spec_for(base_id)
            args = Namespace(resolution=[512])
            with patch("train_diffusers.resolve_image_source_items", return_value=[]) as mock_resolve:
                train_diffusers._resolve_diffusers_source_items(args, spec)
            _, kwargs = mock_resolve.call_args
            self.assertEqual(kwargs["vae_resize_factor"], expected_step)

    def test_train_sana_flag_translation_video_vs_image_defaults(self):
        video_args = _parse_sana([
            "--model_id", "Efficient-Large-Model/SANA-Video_2B_480p_diffusers",
            "--is_video",
        ])
        self.assertEqual(video_args.base, "sana-video")
        self.assertEqual(video_args.latent_norm, "wan_channel_norm")
        self.assertEqual(video_args.latent_sample, "mode")
        self.assertEqual(video_args.flow_shift, 3.0)
        self.assertEqual(video_args.vae_dtype, "bf16")

        image_args = _parse_sana([
            "--model_id", "Efficient-Large-Model/SANA1.5_1.6B_1024px_diffusers",
        ])
        self.assertEqual(image_args.base, "sana")
        self.assertEqual(image_args.latent_norm, "scaling_factor")
        self.assertEqual(image_args.latent_sample, "sample")
        self.assertIsNone(image_args.flow_shift)
        self.assertEqual(image_args.vae_dtype, "bf16")


class TestTrainDiffusersEndToEndDryRun(unittest.TestCase):
    """Synthetic end-to-end dry runs of train_diffusers_loop (bd s6t.5, bd fmd)."""

    def _dry_run(self, base_id: str, *, max_epochs: int = 1, max_steps: int | None = 1,
                 batches_per_epoch: int = 1, extra_argv: tuple[str, ...] = ()):
        """Drive the real training loop on a synthetic model.

        Returns the checkpoint path of every ``save_diffusers_model`` call, so a
        test can read which epochs got saved. ``--save_every`` is set above any
        step count used here: the step cadence then never fires, leaving only the
        epoch cadence under test plus the loop's unconditional final save.
        """
        spec = spec_for(base_id)
        model = _make_synthetic_model(spec)
        argv = [
            "--model_id", f"dummy/{base_id}",
            "--base", base_id,
            "--max_epochs", str(max_epochs),
            "--batch_size", "2",
            "--resolution", "256",
            "--save_every", "100000",
            "--log_step", "1",
            "--ema_device", "cpu",
            "--ema_decay_rate", "0.99",
            "--ema_update_interval", "0",
        ]
        if max_steps is not None:
            argv += ["--max_steps", str(max_steps)]
        argv += list(extra_argv)
        if spec.is_video:
            argv.append("--is_video")
        args, resolved_spec = _parse_diffusers(argv)
        self.assertEqual(resolved_spec.id, base_id)

        device = torch.device("cpu")
        with tempfile.TemporaryDirectory() as tmpdir:
            train_diffusers._init_diffusers_ema(model, args, device, tmpdir)
            self.assertIsNotNone(model.backbone_ema)

            tv = train_diffusers.setup_diffusers_training_variables(args)
            opt = _DummyOptimizer(model.backbone.parameters())

            img_shape = (2, 3, 2, 8, 8) if spec.is_video else (2, 3, 8, 8)
            batch = {
                "image": torch.randn(*img_shape),
                "captions": {"default": ["a cat", "a dog"]},
                "pathnames": ["a.png", "b.png"],
                "cond_dropout": [0.0, 0.0],
                "loss_scale": torch.ones(2),
                "runt_size": 0,
            }
            batches = [batch] * batches_per_epoch

            class _FakeDataset:
                def shuffle(self, **kwargs):
                    pass

            def _fake_encode(m, captions, dev, **kwargs):
                b = len(captions)
                return ConditioningBatch(
                    embeds=torch.randn(b, 4, 8, device=dev, dtype=torch.float32),
                    mask=torch.ones(b, 4, device=dev, dtype=torch.bool),
                )

            def _fake_null(m, dev, **kwargs):
                return ConditioningBatch(
                    embeds=torch.zeros(1, 4, 8, device=dev, dtype=torch.float32),
                    mask=torch.ones(1, 4, device=dev, dtype=torch.bool),
                )

            with patch("train_diffusers.encode_conditioning", side_effect=_fake_encode), \
                 patch("train_diffusers.encode_null_conditioning", side_effect=_fake_null), \
                 patch("train_diffusers.save_diffusers_model") as mock_save:
                train_diffusers.train_diffusers_loop(
                    model=model,
                    ed_optimizer=opt,
                    tv=tv,
                    dataset=_FakeDataset(),
                    data_loader=batches,
                    log_writer=_DummyWriter(),
                    device=device,
                    args=args,
                    sample_generator=_DummySampleGenerator(),
                    logdir=tmpdir,
                    plugin_runner=None,
                    validator=None,
                )

            expected_steps = (max_steps if max_steps is not None
                              else max_epochs * batches_per_epoch)
            self.assertEqual(opt.step_count, expected_steps)
            return [call.args[0] for call in mock_save.call_args_list]

    def _run_one_step_for_spec(self, base_id: str):
        self.assertGreaterEqual(len(self._dry_run(base_id)), 1)

    def _saved_epochs(self, ckpt_paths):
        """Epoch numbers read back out of _make_ckpt_path()-style directory names."""
        return [os.path.basename(path).split("-ep")[1].split("-")[0] for path in ckpt_paths]

    def test_save_epoch_predicate_uses_pre_increment_local_step(self):
        """Guard for bd fmd: the loop has to ask BEFORE advancing local_step.

        ``local_step == 0`` only holds on the way into a step, so evaluating the
        predicate after ``local_step += 1`` made --save_every_n_epochs dead code.
        """
        args = Namespace(save_every_n_epochs=2, save_ckpts_from_n_epochs=0, max_epochs=6)
        fired = [(epoch, step)
                 for epoch in range(6)
                 for step in range(2)
                 if train_diffusers._is_first_step_of_save_epoch(epoch, step, args)]
        self.assertEqual(fired, [(2, 0), (4, 0)])
        post_increment = [(epoch, step)
                          for epoch in range(6)
                          for step in range(2)
                          if train_diffusers._is_first_step_of_save_epoch(epoch, step + 1, args)]
        self.assertEqual(post_increment, [])

    def test_epoch_cadence_saves_fire_in_the_real_loop(self):
        """6 epochs x 2 steps with --save_every_n_epochs 2 saves epochs 2 and 4."""
        ckpts = self._dry_run("sana", max_epochs=6, max_steps=None, batches_per_epoch=2,
                              extra_argv=["--save_every_n_epochs", "2"])
        # epochs 2 and 4 from the cadence, then the loop's unconditional final save
        self.assertEqual(self._saved_epochs(ckpts), ["02", "04", "05"])

    def test_disabled_epoch_cadence_leaves_only_the_final_save(self):
        ckpts = self._dry_run("sana", max_epochs=4, max_steps=None, batches_per_epoch=1,
                              extra_argv=["--save_every_n_epochs", "0"])
        self.assertEqual(self._saved_epochs(ckpts), ["03"])

    def test_one_step_dry_run_sana_image(self):
        self._run_one_step_for_spec("sana")

    def test_one_step_dry_run_sana_video(self):
        self._run_one_step_for_spec("sana-video")


if __name__ == "__main__":
    unittest.main()
