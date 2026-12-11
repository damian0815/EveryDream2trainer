"""Producer <-> Consumer LoRA + Training Adapter contract tests (bd s6t.6).

Uses tiny random-init diffusers transformers (zero downloads, CPU-only) to prove:
1. lora_target='pipeline' (sana, zimage) and lora_target='transformer' save
   clean safetensors keys matching diffusers / diffusers-ui expectations and
   round-trip on reload.
2. Z-Image-Turbo dual-adapter flow (frozen 'training_adapter' + trainable
   'default'):
   - optimizer step updates ONLY 'default' (frozen adapter weights bit-identical)
   - disable_training_adapter() activates only 'default' and restores both on exit
   - save_diffusers_lora() writes ONLY 'default' keys (zero training_adapter leak)
"""
import os
import tempfile
import unittest
from types import SimpleNamespace

import safetensors.torch
import torch
from diffusers import SanaTransformer2DModel, ZImageTransformer2DModel
from peft import LoraConfig

from core.flow_match_model import TrainFlowMatchEulerDiscreteScheduler
from model.bases import TrainBaseSpec, spec_for
from model.diffusers_training_model import (
    DiffusersTrainingModel,
    _freeze_adapter,
    save_diffusers_lora,
)


def _tiny_sana_transformer() -> SanaTransformer2DModel:
    return SanaTransformer2DModel(
        in_channels=4,
        out_channels=4,
        num_attention_heads=2,
        attention_head_dim=8,
        num_layers=1,
        num_cross_attention_heads=2,
        cross_attention_head_dim=8,
        cross_attention_dim=16,
        caption_channels=16,
        sample_size=8,
        patch_size=1,
    )


def _tiny_zimage_transformer() -> ZImageTransformer2DModel:
    return ZImageTransformer2DModel(
        in_channels=16,
        dim=64,
        n_layers=1,
        n_refiner_layers=1,
        n_heads=2,
        n_kv_heads=2,
        cap_feat_dim=32,
        axes_dims=[8, 12, 12],
    )


class TestDiffusersLoRAContract(unittest.TestCase):
    """Saved LoRA safetensors keys round-trip cleanly for pipeline and transformer targets."""

    def test_sana_pipeline_lora_save_and_reload_round_trip(self):
        spec = spec_for("sana")
        backbone = _tiny_sana_transformer()
        backbone.add_adapter(
            LoraConfig(r=4, lora_alpha=4, target_modules=list(spec.lora_targets["backbone"])),
            adapter_name="default",
        )
        # Perturb lora_B so weights are non-zero
        for name, param in backbone.named_parameters():
            if "lora_B" in name:
                torch.nn.init.normal_(param, std=0.05)

        model = DiffusersTrainingModel(
            spec=spec,
            noise_scheduler=TrainFlowMatchEulerDiscreteScheduler(num_train_timesteps=100),
            text_encoder=None,
            tokenizer=None,
            backbone=backbone,
            vae=None,
            model_id="dummy/sana",
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            save_diffusers_lora(model, tmpdir)
            lora_file = os.path.join(tmpdir, "pytorch_lora_weights.safetensors")
            self.assertTrue(os.path.isfile(lora_file))

            saved_sd = safetensors.torch.load_file(lora_file)
            self.assertGreater(len(saved_sd), 0)
            # Pipeline-target LoRAs are prefixed with 'transformer.' for diffusers load_lora_weights
            self.assertTrue(
                all(k.startswith("transformer.") for k in saved_sd),
                f"Expected transformer.* keys, got sample: {list(saved_sd)[:5]}",
            )

            # Reload into a fresh tiny transformer via diffusers load_lora_adapter (expects transformer.* prefix)
            fresh = _tiny_sana_transformer()
            fresh.load_lora_adapter(saved_sd, adapter_name="reloaded")
            reloaded_sd = {
                k: v for k, v in fresh.state_dict().items() if "lora_" in k
            }
            self.assertGreater(len(reloaded_sd), 0)

    def test_transformer_target_lora_save_and_reload(self):
        base_spec = spec_for("sana")
        tf_spec = TrainBaseSpec(**{**base_spec.__dict__, "lora_target": "transformer"})
        backbone = _tiny_sana_transformer()
        backbone.add_adapter(
            LoraConfig(r=4, lora_alpha=4, target_modules=list(tf_spec.lora_targets["backbone"])),
            adapter_name="default",
        )
        for name, param in backbone.named_parameters():
            if "lora_B" in name:
                torch.nn.init.normal_(param, std=0.05)

        model = DiffusersTrainingModel(
            spec=tf_spec,
            noise_scheduler=TrainFlowMatchEulerDiscreteScheduler(num_train_timesteps=100),
            text_encoder=None,
            tokenizer=None,
            backbone=backbone,
            vae=None,
            model_id="dummy/tf_target",
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            save_diffusers_lora(model, tmpdir)
            lora_file = os.path.join(tmpdir, "pytorch_lora_weights.safetensors")
            self.assertTrue(os.path.isfile(lora_file))
            saved_sd = safetensors.torch.load_file(lora_file)
            self.assertGreater(len(saved_sd), 0)
            self.assertTrue(
                all(k.startswith("transformer.") for k in saved_sd),
                f"Expected canonical diffusers transformer.* keys, got sample: {list(saved_sd)[:5]}",
            )

            fresh = _tiny_sana_transformer()
            fresh.load_lora_adapter(saved_sd, adapter_name="reloaded")
            reloaded_sd = {k: v for k, v in fresh.state_dict().items() if "lora_" in k}
            self.assertGreater(len(reloaded_sd), 0)

    def test_zimage_dual_adapter_training_adapter_frozen_disabled_and_excluded(self):
        spec = spec_for("zimage")
        backbone = _tiny_zimage_transformer()

        # 1. Attach trainable 'default' adapter + frozen 'training_adapter'
        targets = list(spec.lora_targets["backbone"])
        backbone.add_adapter(LoraConfig(r=4, lora_alpha=4, target_modules=targets), adapter_name="default")
        backbone.add_adapter(LoraConfig(r=4, lora_alpha=4, target_modules=targets), adapter_name="training_adapter")

        # Give both adapters distinct non-zero weights
        for name, param in backbone.named_parameters():
            if "lora_B" in name:
                torch.nn.init.normal_(param, std=0.05)

        backbone.set_adapters(["training_adapter", "default"])
        _freeze_adapter(backbone, "training_adapter")

        model = DiffusersTrainingModel(
            spec=spec,
            noise_scheduler=TrainFlowMatchEulerDiscreteScheduler(num_train_timesteps=100),
            text_encoder=None,
            tokenizer=None,
            backbone=backbone,
            vae=None,
            model_id="Tongyi-MAI/Z-Image-Turbo",
            has_training_adapter=True,
        )

        # Snapshot frozen training_adapter weights before optimizer step
        ta_before = {
            k: v.detach().clone()
            for k, v in backbone.named_parameters()
            if "training_adapter" in k
        }
        default_before = {
            k: v.detach().clone()
            for k, v in backbone.named_parameters()
            if ".default." in k and v.requires_grad
        }
        self.assertGreater(len(ta_before), 0)
        self.assertGreater(len(default_before), 0)
        self.assertTrue(all(not p.requires_grad for k, p in backbone.named_parameters() if "training_adapter" in k))

        # 2. Forward + backward + optimizer step updates ONLY 'default'
        opt = torch.optim.SGD([p for p in backbone.parameters() if p.requires_grad], lr=1e-1)
        x = [torch.randn(16, 1, 4, 4)]
        t = torch.tensor([0.5])
        cap = [torch.randn(3, 32)]
        out = backbone(x, t, cap)[0][0]
        loss = out.pow(2).mean()
        loss.backward()
        opt.step()
        opt.zero_grad()

        for k, before in ta_before.items():
            after = dict(backbone.named_parameters())[k]
            self.assertTrue(torch.equal(before, after), f"Frozen training_adapter weight {k} mutated!")

        changed = sum(
            not torch.equal(default_before[k], dict(backbone.named_parameters())[k])
            for k in default_before
        )
        self.assertGreater(changed, 0, "Trainable 'default' adapter did not update after optimizer step")

        # 3. disable_training_adapter() activates only 'default' inside context and restores on exit
        with model.disable_training_adapter():
            self.assertEqual(list(backbone.active_adapters()), ["default"])
        self.assertEqual(set(backbone.active_adapters()), {"training_adapter", "default"})
        self.assertTrue(all(not p.requires_grad for k, p in backbone.named_parameters() if "training_adapter" in k))

        # 4. save_diffusers_lora() writes ONLY 'default' keys (zero training_adapter leak)
        with tempfile.TemporaryDirectory() as tmpdir:
            save_diffusers_lora(model, tmpdir)
            lora_file = os.path.join(tmpdir, "pytorch_lora_weights.safetensors")
            self.assertTrue(os.path.isfile(lora_file))
            saved_sd = safetensors.torch.load_file(lora_file)
            self.assertGreater(len(saved_sd), 0)
            self.assertFalse(
                any("training_adapter" in k for k in saved_sd),
                f"training_adapter key leaked into saved LoRA: {[k for k in saved_sd if 'training_adapter' in k]}",
            )


if __name__ == "__main__":
    unittest.main()
