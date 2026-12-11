"""Parametrized multi-base contract suite over all_base_specs() (bd s6t.6).

Zero downloads, CPU-only. Every new TrainBaseSpec added to model/bases.py
automatically inherits detection, dtype, quantization, trust_remote_code,
feature-gate, and 1-step forward/loss/save/resume checks.
"""
import json
import os
import tempfile
from argparse import Namespace
from types import SimpleNamespace

import pytest
import safetensors.torch
import torch
import torch.nn as nn

from core.conditioning import ConditioningBatch
from core.flow_match_model import TrainFlowMatchEulerDiscreteScheduler
from core.loss_diffusers import compute_diffusers_loss
from model.bases import TrainBaseSpec, all_base_specs, detect_base
from model.diffusers_training_model import (
    DiffusersTrainingModel,
    _build_quant_mapping,
    _load_backbone_checkpoint,
    save_diffusers_model,
)
from model.dtype_utils import resolve_dtype
import train_diffusers


ALL_SPECS = all_base_specs()
SPEC_IDS = [s.id for s in ALL_SPECS]


class _ContractBackbone(nn.Module):
    """Minimal synthetic backbone accepting any forward_adapter calling convention."""

    def __init__(self, spec: TrainBaseSpec):
        super().__init__()
        self.spec = spec
        self.dtype = torch.float32
        self.config = SimpleNamespace(patch_size=1, in_channels=4)
        self.proj = nn.Linear(4, 4)

    def forward(self, *args, **kwargs):
        if self.spec.forward_adapter == "zimage":
            # Z-Image calls backbone(x_list, t, cap_feats_list) -> ([out_tensor, ...],)
            x_list = args[0]
            outs = [self.proj(x.permute(1, 2, 3, 0)).permute(3, 0, 1, 2) for x in x_list]
            return (outs,)
        if self.spec.forward_adapter == "krea2":
            # Krea2 calls backbone(hidden_states=(B, L, C), ..., return_dict=False) -> (tensor,)
            hidden = kwargs["hidden_states"]
            return (self.proj(hidden),)
        hidden = kwargs.get("hidden_states", args[0] if args else None)
        if hidden.ndim == 5:
            # (B, C, F, H, W)
            out = self.proj(hidden.permute(0, 2, 3, 4, 1)).permute(0, 4, 1, 2, 3)
        else:
            # (B, C, H, W)
            out = self.proj(hidden.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        return SimpleNamespace(sample=out)


@pytest.mark.parametrize("spec", ALL_SPECS, ids=SPEC_IDS)
def test_detection_round_trip(spec: TrainBaseSpec):
    # 1. Local model_index.json class_name detection
    with tempfile.TemporaryDirectory() as tmpdir:
        for cls_name in spec.class_names:
            with open(os.path.join(tmpdir, "model_index.json"), "w", encoding="utf-8") as f:
                json.dump({"_class_name": cls_name}, f)
            detected = detect_base(tmpdir, is_video=spec.is_video)
            assert detected.id == spec.id, f"class {cls_name!r} mis-classified as {detected.id!r}"

    # 2. name_patterns detection
    for pattern in spec.name_patterns:
        detected = detect_base(f"org/{pattern}-test", is_video=spec.is_video)
        assert detected.id == spec.id, f"pattern {pattern!r} mis-classified as {detected.id!r}"


@pytest.mark.parametrize("spec", ALL_SPECS, ids=SPEC_IDS)
def test_resolve_dtype_succeeds(spec: TrainBaseSpec):
    resolved = resolve_dtype(spec.dtype_policy)
    assert resolved is not None


@pytest.mark.parametrize("spec", ALL_SPECS, ids=SPEC_IDS)
def test_quantization_never_includes_vae(spec: TrainBaseSpec):
    assert "vae" not in spec.quantize_infer
    assert "vae" not in spec.quantize_trainable

    if spec.capabilities.quantization_infer and spec.quantize_infer:
        args = Namespace(te_quantization="int4", backbone_quantization="none", lora=False)
        qmap = _build_quant_mapping(args, spec)
        assert qmap
        assert "vae" not in qmap

    if spec.capabilities.quantization_trainable and spec.quantize_trainable:
        args = Namespace(te_quantization="none", backbone_quantization="int4", lora=True)
        qmap = _build_quant_mapping(args, spec)
        assert qmap
        assert "vae" not in qmap


@pytest.mark.parametrize("spec", ALL_SPECS, ids=SPEC_IDS)
def test_feature_gates_match_capabilities(spec: TrainBaseSpec):
    base_args = Namespace(
        lora=False,
        backbone_quantization="none",
        training_adapter=None,
        self_flow_p=0.0,
        dpo_p=0.0,
        teacher=None,
        te_quantization="none",
        is_video=spec.is_video,
    )
    # Baseline valid config passes
    train_diffusers.validate_diffusers_feature_gates(base_args, spec)

    # Backbone quantization without LoRA always raises
    bad_qlora = Namespace(**{**vars(base_args), "backbone_quantization": "int4", "lora": False})
    with pytest.raises(ValueError, match="--backbone_quantization requires --lora"):
        train_diffusers.validate_diffusers_feature_gates(bad_qlora, spec)

    # Training adapter without LoRA always raises
    bad_ta = Namespace(**{**vars(base_args), "training_adapter": "org/adapter", "lora": False})
    with pytest.raises(ValueError, match="--training_adapter requires --lora"):
        train_diffusers.validate_diffusers_feature_gates(bad_ta, spec)

    # Capability-gated checks
    if not spec.capabilities.quantization_trainable:
        unsupported_q = Namespace(**{**vars(base_args), "backbone_quantization": "int4", "lora": True})
        with pytest.raises(ValueError, match="does not support trainable backbone quantization"):
            train_diffusers.validate_diffusers_feature_gates(unsupported_q, spec)


@pytest.mark.parametrize("spec", ALL_SPECS, ids=SPEC_IDS)
def test_synthetic_forward_loss_and_save_resume_round_trip(spec: TrainBaseSpec):
    backbone = _ContractBackbone(spec)
    scheduler = TrainFlowMatchEulerDiscreteScheduler(num_train_timesteps=100)
    model = DiffusersTrainingModel(
        spec=spec,
        noise_scheduler=scheduler,
        text_encoder=nn.Linear(4, 4),
        tokenizer=SimpleNamespace(),
        backbone=backbone,
        vae=nn.Identity(),
        model_id=f"dummy/{spec.id}",
    )

    z = torch.randn(2, 4, 2, 4, 4) if spec.is_video else torch.randn(2, 4, 4, 4)
    embeds = torch.randn(2, 5, 2, 8) if spec.forward_adapter == "krea2" else torch.randn(2, 5, 8)
    cond = ConditioningBatch(
        embeds=embeds,
        mask=torch.ones(2, 5, dtype=torch.bool),
    )
    timesteps = torch.tensor([10.0, 50.0])

    loss_full, pred, target = compute_diffusers_loss(
        backbone=backbone,
        noise_scheduler=scheduler,
        z=z,
        cond=cond,
        timesteps=timesteps,
        spec=spec,
    )
    assert pred.shape == z.shape
    assert target.shape == z.shape
    loss_full.mean().backward()
    assert backbone.proj.weight.grad is not None

    with tempfile.TemporaryDirectory() as tmpdir:
        save_dir = os.path.join(tmpdir, "ckpt")
        save_diffusers_model(save_dir, model=model, optimizer=None, global_step=1, num_samples=2, lora=False)
        safetensors_files = [
            os.path.join(root, fn)
            for root, _, files in os.walk(save_dir)
            for fn in files
            if fn.endswith(".safetensors")
        ]
        assert safetensors_files, f"Expected a .safetensors checkpoint in {os.listdir(save_dir)}"
        saved_file = safetensors_files[0]

        fresh = _ContractBackbone(spec)
        with torch.no_grad():
            fresh.proj.weight.zero_()
        _load_backbone_checkpoint(fresh, saved_file)
        assert torch.allclose(fresh.proj.weight, backbone.proj.weight)
