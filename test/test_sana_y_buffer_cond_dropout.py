"""Unit tests for --sana_cond_dropout y_buffer (bd EveryDream2trainer-awj).

Reference-parity cond dropout: drop rows are replaced with a TRAINED
sana_y_embedding parameter on the backbone, the attention mask is left
untouched (upstream CaptionEmbedder.token_drop semantics), and the buffer
round-trips through checkpoints (backbone state dict / LoRA sidecar).
"""
import os
import tempfile
import unittest
from argparse import Namespace
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.nn as nn

from core.conditioning import (
    Y_EMBEDDING_PARAM,
    Y_EMBEDDING_SIDECAR,
    Y_EMBEDDING_STATE_KEYS,
    ConditioningBatch,
    apply_y_buffer_cond_dropout,
    seed_sana_y_buffer,
    uses_y_buffer_cond_dropout,
)


def _spec(conditioning_kind):
    return SimpleNamespace(id=conditioning_kind, conditioning_kind=conditioning_kind)


def _stub_model(backbone, *, conditioning_kind="gemma_chi",
                text_encoder=None, tokenizer=None, max_sequence_length=300):
    """Duck-typed DiffusersTrainingModel stub: only the attributes the
    y-buffer code path reads."""
    return SimpleNamespace(
        spec=_spec(conditioning_kind),
        backbone=backbone,
        text_encoder=text_encoder,
        tokenizer=tokenizer,
        max_sequence_length=max_sequence_length,
        complex_human_instruction=[],
        dtype=torch.float32,
        device=torch.device("cpu"),
        load_textenc_to_device=lambda device: None,
    )


def _backbone_with_buffer(buffer):
    backbone = nn.Module()
    backbone.register_parameter(Y_EMBEDDING_PARAM,
                                torch.nn.Parameter(buffer.clone()))
    return backbone


class TestModeDispatch(unittest.TestCase):
    def test_sana_y_buffer_mode_selects(self):
        model = _stub_model(nn.Module())
        self.assertTrue(uses_y_buffer_cond_dropout(
            model, Namespace(sana_cond_dropout="y_buffer")))
        self.assertFalse(uses_y_buffer_cond_dropout(
            model, Namespace(sana_cond_dropout="reencode")))

    def test_default_args_keep_reencode(self):
        # old Namespace-style configs may not carry the flag at all
        model = _stub_model(nn.Module())
        self.assertFalse(uses_y_buffer_cond_dropout(model, Namespace()))

    def test_y_buffer_rejected_on_non_sana_base(self):
        model = _stub_model(nn.Module(), conditioning_kind="zimage")
        with self.assertRaises(ValueError):
            uses_y_buffer_cond_dropout(model, Namespace(sana_cond_dropout="y_buffer"))


class TestApplyYBufferDrop(unittest.TestCase):
    def test_replaces_rows_keeps_mask_and_trains_buffer(self):
        buffer = torch.arange(4 * 2, dtype=torch.float32).view(4, 2)
        model = _stub_model(_backbone_with_buffer(buffer))
        embeds = torch.ones(2, 3, 2)
        mask = torch.tensor([[1, 1, 1], [1, 1, 0]])
        out = apply_y_buffer_cond_dropout(
            model, ConditioningBatch(embeds=embeds, mask=mask),
            torch.tensor([True, False]))

        # dropped row = buffer sliced to batch N; other row untouched
        self.assertTrue(torch.equal(out.embeds[0], buffer[:3]))
        self.assertTrue(torch.equal(out.embeds[1], embeds[1]))
        # reference parity: attention mask is NEVER rewritten
        self.assertTrue(torch.equal(out.mask, mask))
        self.assertIsNone(out.pooled_embeds)
        self.assertEqual(out.extras, {})

        # the buffer participates in autograd so it trains
        self.assertTrue(out.embeds.requires_grad)
        out.embeds.sum().backward()
        param = model.backbone.get_parameter(Y_EMBEDDING_PARAM)
        self.assertIsNotNone(param.grad)
        self.assertTrue(torch.equal(param.grad,
                                    torch.tensor([[1., 1.], [1., 1.], [1., 1.], [0., 0.]])))

    def test_no_row_selected_is_value_noop_but_stays_in_graph(self):
        buffer = torch.ones(4, 2)
        model = _stub_model(_backbone_with_buffer(buffer))
        cond = ConditioningBatch(embeds=torch.zeros(2, 3, 2),
                                 mask=torch.ones(2, 3, dtype=torch.long))
        out = apply_y_buffer_cond_dropout(model, cond,
                                          torch.tensor([False, False]))
        self.assertTrue(torch.equal(out.embeds, cond.embeds))
        self.assertTrue(out.embeds.requires_grad)  # DDP: param in graph every step

    def test_buffer_longer_than_batch_is_sliced(self):
        buffer = torch.arange(6 * 2, dtype=torch.float32).view(6, 2)
        model = _stub_model(_backbone_with_buffer(buffer))
        out = apply_y_buffer_cond_dropout(
            model, ConditioningBatch(embeds=torch.ones(1, 3, 2)),
            torch.tensor([True]))
        self.assertTrue(torch.equal(out.embeds[0], buffer[:3]))

    def test_batch_longer_than_buffer_pads_with_zeros(self):
        # CHI budgets can push batch N past the 300-token buffer; the padded
        # tail mirrors ED's reencode null padding (those positions are pad in
        # the reference too — it trains at fixed model_max_length).
        buffer = torch.arange(2 * 2, dtype=torch.float32).view(2, 2) + 1
        model = _stub_model(_backbone_with_buffer(buffer))
        out = apply_y_buffer_cond_dropout(
            model, ConditioningBatch(embeds=torch.ones(1, 4, 2)),
            torch.tensor([True]))
        self.assertTrue(torch.equal(out.embeds[0, :2], buffer))
        self.assertTrue(torch.equal(out.embeds[0, 2:], torch.zeros(2, 2)))

    def test_missing_buffer_raises(self):
        model = _stub_model(nn.Module())
        with self.assertRaises(RuntimeError):
            apply_y_buffer_cond_dropout(
                model, ConditioningBatch(embeds=torch.ones(1, 2, 2)),
                torch.tensor([True]))


class TestSeed(unittest.TestCase):
    def test_pretrained_attaches_trainable_parameter(self):
        model = _stub_model(nn.Module())
        value = torch.arange(3 * 2, dtype=torch.float32).view(3, 2)
        param = seed_sana_y_buffer(model, pretrained=value)
        self.assertTrue(param.requires_grad)
        self.assertIn(Y_EMBEDDING_PARAM, dict(model.backbone.named_parameters()))
        self.assertTrue(torch.equal(model.backbone.get_parameter(Y_EMBEDDING_PARAM), value))

    def test_reseed_with_pretrained_refreshes_in_place(self):
        buffer = torch.zeros(3, 2)
        model = _stub_model(_backbone_with_buffer(buffer))
        fresh = torch.ones(3, 2)
        param = seed_sana_y_buffer(model, pretrained=fresh)
        self.assertTrue(torch.equal(param, fresh))

    def test_encode_seed_uses_reference_null_recipe(self):
        # no resume tensor → seed from the full-width '' encode, CHI excluded
        # (upstream precompute: diffusion/model/nets/sana.py lines 396-410)
        model = _stub_model(nn.Module(), max_sequence_length=7,
                           text_encoder=object(), tokenizer=object())
        fake_embeds = torch.arange(1 * 5 * 2, dtype=torch.float32).view(1, 5, 2)
        with patch("model.sana_text_encoder.encode_prompts",
                   return_value=(fake_embeds, None)) as enc:
            param = seed_sana_y_buffer(model)
        kwargs = enc.call_args.kwargs
        self.assertTrue(kwargs["pad_to_max_length"])
        self.assertIsNone(kwargs["complex_human_instruction"])
        self.assertEqual(kwargs["max_sequence_length"], 7)
        self.assertEqual(tuple(param.shape), (5, 2))
        self.assertTrue(torch.equal(param, fake_embeds[0]))

    def test_load_diffusers_rejects_y_buffer_on_foreign_spec(self):
        from model.diffusers_training_model import load_diffusers_model
        args = Namespace(sana_cond_dropout="y_buffer", model_id="x",
                         resume_from=None)
        with self.assertRaises(ValueError):
            load_diffusers_model(args, SimpleNamespace(
                id="zimage", conditioning_kind="zimage"))


class TestCheckpointRoundTrip(unittest.TestCase):
    def _save_backbone(self, tmp, extra=None):
        from safetensors.torch import save_file
        backbone = nn.Sequential(nn.Linear(2, 2))
        path = os.path.join(tmp, "transformer_gs00001.safetensors")
        state = {k: v.clone() for k, v in backbone.state_dict().items()}
        if extra is not None:
            state.update(extra)
        save_file(state, path)
        return backbone, path

    def test_pop_keys_extracts_buffer_and_loads_rest(self):
        from model.diffusers_training_model import _load_backbone_checkpoint
        buffer = torch.arange(4 * 2, dtype=torch.float32).view(4, 2)
        with tempfile.TemporaryDirectory() as tmp:
            backbone, path = self._save_backbone(
                tmp, {Y_EMBEDDING_PARAM: buffer})
            found = _load_backbone_checkpoint(
                backbone, path, pop_keys=Y_EMBEDDING_STATE_KEYS)
            self.assertTrue(torch.equal(found, buffer))

    def test_official_key_spelling_also_recognised(self):
        from model.diffusers_training_model import _load_backbone_checkpoint
        buffer = torch.ones(4, 2)
        with tempfile.TemporaryDirectory() as tmp:
            backbone, path = self._save_backbone(
                tmp, {"y_embedder.y_embedding": buffer})
            found = _load_backbone_checkpoint(
                backbone, path, pop_keys=Y_EMBEDDING_STATE_KEYS)
            self.assertTrue(torch.equal(found, buffer))

    def test_strict_load_still_rejects_unknown_keys(self):
        from model.diffusers_training_model import _load_backbone_checkpoint
        with tempfile.TemporaryDirectory() as tmp:
            backbone, path = self._save_backbone(tmp, {"bogus": torch.ones(1)})
            with self.assertRaises(RuntimeError):
                _load_backbone_checkpoint(backbone, path)

    def test_lora_sidecar_written_by_save(self):
        # save_diffusers_lora writes the sidecar through the same key layout
        # _load_y_embedding_sidecar reads; round-trip the pair directly.
        from safetensors.torch import save_file
        from model.diffusers_training_model import _load_y_embedding_sidecar
        buffer = torch.arange(3 * 2, dtype=torch.float32).view(3, 2)
        with tempfile.TemporaryDirectory() as tmp:
            self.assertIsNone(_load_y_embedding_sidecar(tmp))
            save_file({Y_EMBEDDING_PARAM: buffer},
                      os.path.join(tmp, Y_EMBEDDING_SIDECAR))
            found = _load_y_embedding_sidecar(tmp)
            self.assertTrue(torch.equal(found, buffer))


if __name__ == "__main__":
    unittest.main()
