"""
Copyright [2022-2023] Victor C Hall

Licensed under the GNU Affero General Public License;
You may not use this code except in compliance with the License.
You may obtain a copy of the License at

    https://www.gnu.org/licenses/agpl-3.0.en.html

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
"""

import logging
import itertools
import os
from functools import partial
from itertools import chain
from typing import Generator

import math
import torch
from diffusers import UNet2DConditionModel
import json
from pathlib import Path

from prodigyopt import Prodigy
from torch.cuda.amp import GradScaler
from diffusers.optimization import get_scheduler

from colorama import Fore, Style
import pprint

from torch.optim import Optimizer
from torch.optim.lr_scheduler import LambdaLR

from optimizer.block_order_unet import ProgressiveUnlock
from utils.distributed import sync_ddp_gradients
from optimizer.per_unet_layer_scales import ParamGroupBuilder
from plugins.plugins import PluginRunner
import re

from utils.distributed import get_rank

BETAS_DEFAULT = [0.9, 0.999]
EPSILON_DEFAULT = 1e-8
WEIGHT_DECAY_DEFAULT = 0.01
LR_DEFAULT = 1e-6
OPTIMIZER_TE_STATE_FILENAME = "optimizer_te.pt"
OPTIMIZER_UNET_STATE_FILENAME = "optimizer_unet.pt"
OPTIMIZER_SELF_FLOW_PROJ_STATE_FILENAME = "optimizer_self_flow_proj.pt"
SCALER_STATE_FILENAME = "scaler.pt"


class InfOrNanException(Exception):
    pass


class LRSteering:
    def __init__(self):
        self.steer_file = Path("steer_lr.tweak")
        self.target_lr = None
        self.start_lr = None
        self.tween_steps = 0
        self.current_step = 0

    def apply_steering_if_necessary(self, schedulers):
        """Apply tweening if active."""

        self._check_for_steering(schedulers)

        if self.target_lr is None or self.current_step >= self.tween_steps:
            return

        # Linear interpolation
        self.current_step += 1
        progress = self.current_step / self.tween_steps

        for scheduler, start_lr in zip(schedulers, self.start_lr):
            new_lr = start_lr + (self.target_lr - start_lr) * progress
            self._set_base_lr(scheduler, new_lr)
            logging.info(
                f" * LRSteering tween step {self.current_step}/{self.tween_steps} tweaked base LR to {new_lr}"
            )

        # Clear steering when done
        if self.current_step >= self.tween_steps:
            self.target_lr = None

    def _check_for_steering(self, schedulers):
        """Check for steering file and initialize tweening if found."""
        if not self.steer_file.exists():
            return

        try:
            with open(self.steer_file) as f:
                config = json.load(f)

            self.target_lr = config["new_lr"]
            self.tween_steps = config["tween_steps"]
            self.start_lr = [self._get_base_lr(s) for s in schedulers]
            self.current_step = 0
            logging.info(
                f" * LRSteering tweaking LR from {self.start_lr} to {self.target_lr} over {self.tween_steps} steps"
            )

            # Remove file after reading
            self.steer_file.unlink()

        except (json.JSONDecodeError, KeyError, IOError) as e:
            print(f"Error reading steer file: {e}")

    def _get_base_lr(self, scheduler):
        """Get the base LR from a scheduler."""
        return scheduler.optimizer.param_groups[0]["lr"]

    def _set_base_lr(self, scheduler, lr):
        """Set the base LR for a scheduler."""
        for param_group in scheduler.optimizer.param_groups:
            param_group["lr"] = lr



#: storage classes that ARE the value they represent — everything else a
#: ``parameters()`` walk can hit is a quantized or packed view.
_PLAIN_WEIGHT_TYPES = (torch.Tensor, torch.nn.Parameter)


def _is_opaque_weight(param) -> bool:
    """True when a parameter's stored form is not the value it represents.

    Covers both quantizers without importing either: a torchao weight is a Tensor
    *subclass* (``Int8Tensor``/``Float8Tensor``) whose ops torchao has not
    implemented, and a bitsandbytes weight is a plain codes tensor with its real
    shape/offsets parked in ``quant_state``.

    ``type()`` membership rather than ``isinstance``: ``nn.Parameter`` IS a Tensor
    subclass, so isinstance would classify every ordinary trainable weight as
    quantized and silently zero out the norm curves.
    """
    if getattr(param, "quant_state", None) is not None:      # bitsandbytes
        return True
    return type(param) not in _PLAIN_WEIGHT_TYPES


class EveryDreamOptimizer:
    """
    Wrapper to manage optimizers
    resume_ckpt_path: path to resume checkpoint, will try to load state (.pt) files if they exist
    optimizer_config: config for the optimizers
    text_encoder: text encoder model parameters
    unet: unet model parameters
    """

    def __init__(
        self,
        args,
        optimizer_config,
        model: "TrainingModel",
        epoch_len,
        plugin_runner: PluginRunner,
        log_writer=None,
    ):
        self.num_optimizer_steps = 0
        #self.optimizer_step_interval = 1
        #self.last_optimizer_step_gs = 0

        if optimizer_config is None:
            raise ValueError("missing optimizer_config")
        if "doc" in optimizer_config:
            del optimizer_config["doc"]
        print("\n raw optimizer_config:")
        pprint.pprint(optimizer_config)

        self.epoch_len = epoch_len
        self.max_epochs = args.max_epochs
        self.unet = model.unet  # needed for weight norm logging, unet.parameters() has to be called again, Diffusers quirk
        self.text_encoder = model.text_encoder
        self.text_encoder_2 = model.text_encoder_2
        self.log_writer = log_writer
        self._opt_log_max: dict[str, float] = {}
        self._opaque_weights_noted = False
        self._steps_since_optimizer = 0
        self.te_config, self.base_config = self.get_final_optimizer_configs(
            args, optimizer_config
        )
        self.te_freeze_config = optimizer_config.get("text_encoder_freezing", {})
        self.unet_component_lr_config = optimizer_config.get("unet_component_lr", {})
        print(" Final unet optimizer config:")
        pprint.pprint(self.base_config)
        print(" Final text encoder optimizer config:")
        pprint.pprint(self.te_config)
        if self.unet_component_lr_config:
            print(" UNet component-specific learning rates:")
            pprint.pprint(self.unet_component_lr_config)

        self.grad_accum = args.grad_accum
        self.next_grad_accum_step = self.grad_accum
        self.clip_grad_norm = args.clip_grad_norm
        self.apply_grad_scaler_step_tweaks = optimizer_config.get(
            "apply_grad_scaler_step_tweaks", True
        )

        self.transformer_lr_scale = optimizer_config.get("transformer_lr_scale", 10.0)

        if "use_grad_scaler" in optimizer_config:
            logging.warning(
                "* Ignoring use_grad_scaler entry in optimizer config, will be set automatically"
            )
        self.is_training_unet = not args.disable_unet_training
        self.is_training_te = not args.disable_textenc_training
        if (self.is_training_unet and model.unet.dtype == torch.bfloat16) or (self.is_training_te and model.text_encoder.dtype == torch.bfloat16):
            self.use_grad_scaler = False
            logging.info("* bfloat16 unet/te: no grad scaler")
        elif (self.is_training_unet and model.unet.dtype == torch.float16) or (self.is_training_te and model.text_encoder.dtype == torch.float16):
            self.use_grad_scaler = True
            logging.info("* float16 unet/te: using grad scaler")
        elif args.amp:
            if args.amp_without_grad_scaler:
                self.use_grad_scaler = False
                logging.info("* AMP in use but --amp_without_grad_scaler was passed -> no grad scaler")
            else:
                self.use_grad_scaler = True
                logging.info(f"* AMP in use: using grad scaler")
        else:
            self.use_grad_scaler = False
            logging.info("* no grad scaler")

        self.log_grad_norm = optimizer_config.get("log_grad_norm", True)

        if args.lora:
            self.text_encoder_params, self.unet_params = self.setup_lora_training(
                args, model
            )
        else:
            if self.is_training_te:
                self.text_encoder_params = list(self._apply_text_encoder_freeze(model.text_encoder)) + (
                    list(self._apply_text_encoder_freeze(model.text_encoder_2))
                    if model.text_encoder_2 is not None
                    else []
                )

            else:
                self.text_encoder_params = []
            if self.is_training_unet:
                self.unet_params = self._apply_unet_freeze(
                    model.unet,
                    unet_freeze_config=optimizer_config.get("unet_freezing", {}),
                    cross_attention_dim_to_find=2048
                    if model.is_sdxl
                    else model.text_encoder.config.hidden_size,
                    unet_freeze_regex=args.unet_freeze_regex,
                )
            else:
                self.unet_params = []

        if self.is_training_unet:
            print("unet/transformer parameters training:")
            for n, p in self.unet.named_parameters():
                print(f"{' ' if p.requires_grad else '❄️'} {n}")
            unfrozen_parameter_count = len(
                [p for p in self.unet.parameters() if p.requires_grad]
            )
            if unfrozen_parameter_count == 0:
                raise ValueError(
                    "All UNet parameters are frozen, nothing to train! Double-check your freeze config."
                )

        if args.debug_unet_freeze_regex:
            logging.info("--debug_unet_freeze_regex passed - bailing out")
            exit(0)

        self.text_encoder_params, _ = plugin_runner.run_add_parameters(
            self.text_encoder_params, []
        )
        # If plugins injected TE params (e.g. TI offsets), enable TE optimizer
        # even when disable_textenc_training is True
        if self.text_encoder_params and args.disable_textenc_training:
            self.is_training_te = True
            logging.info(" * Plugin injected text encoder parameters — enabling TE optimizer")

        self.param_group_builder = ParamGroupBuilder(args.optimizer_param_grouping, betas=self.base_config["betas"], weight_decay=self.base_config["weight_decay"], base_lr=self.base_config["lr"])
        if not args.disable_textenc_training:
            raise NotImplementedError("Text encoder training is currently not available - need to add TE LR support to ParamGroupBuilder logic")

        self.optimizers = []
        self.optimizer_te_2 = None  # todo: support 2nd text encoder optimizer
        self.optimizer_te, self.optimizer_unet = self.create_optimizers(
            args, self.text_encoder_params, self.unet_params
        )
        if self.optimizer_te is not None:
            self.optimizers.append(self.optimizer_te)
        if self.optimizer_te_2 is not None:
            self.optimizers.append(self.optimizer_te_2)
        if self.optimizer_unet is not None:
            self.optimizers.append(self.optimizer_unet)

        self.lr_schedulers = []
        schedulers = self.create_lr_schedulers(args, optimizer_config)

        # ── Self-Flow projection head: separate small optimizer ──────────────
        self.optimizer_self_flow_proj = None
        self.lr_scheduler_self_flow_proj = None
        self.self_flow_freeze_steps = getattr(args, 'self_flow_freeze_steps', 0)

        if model.self_flow_proj_head is not None:
            self.optimizer_self_flow_proj = torch.optim.AdamW(
                model.self_flow_proj_head.parameters(),
                lr=args.self_flow_lr,
                weight_decay=0.0,
            )
            self.optimizers.append(self.optimizer_self_flow_proj)

            if self.self_flow_freeze_steps > 0:
                num_self_flow_mlp_training_steps = self.self_flow_freeze_steps
            else:
                total = self.epoch_len * self.max_epochs
                num_self_flow_mlp_training_steps = int(total * 1.5)

            self.lr_scheduler_self_flow_proj = get_scheduler(
                "cosine",
                optimizer=self.optimizer_self_flow_proj,
                num_warmup_steps=args.self_flow_lr_warmup_steps,
                num_training_steps=num_self_flow_mlp_training_steps,
            )
            self.lr_schedulers.append(self.lr_scheduler_self_flow_proj)

            logging.info(
                f"Self-Flow: created separate AdamW optimizer for MLP "
                f"(lr={args.self_flow_lr}, warmup={args.self_flow_lr_warmup_steps}, "
                f"freeze={self.self_flow_freeze_steps})"
            )
        self.lr_schedulers.extend(schedulers)

        self.lr_steering = LRSteering()

        if args.amp and self.use_grad_scaler:
            self.scaler = GradScaler(
                enabled=args.amp,
                init_scale=args.init_grad_scale or 2**17.5,
                growth_factor=2,
                backoff_factor=1.0 / 2,
                growth_interval=25,
            )
        else:
            self.scaler = None

        if args.resume_ckpt is not None:
            self.load(args.resume_ckpt)
        if args.optimizer_progressive_unlock:
            self.progressive_unlock = ProgressiveUnlock(
                optimizer=self.optimizer_unet,
                model=self.unet,
                total_steps=(epoch_len * self.max_epochs) / 0.95,
                param_group_builder=self.param_group_builder,
                order_by_distance_to_qk=args.optimizer_progressive_unlock_by_qk_proximity,
                initial_step_offset=self.base_config['lr_advance_steps']
            )
            self.progressive_unlock.step(0)
        else:
            self.progressive_unlock = None

        logging.info(
            f" Grad scaler enabled: {self.scaler is not None and self.scaler.is_enabled()} (amp mode)"
        )

    def _log_gradient_normal(self, parameters: Generator, label: str, log_action=None):
        total_norm = self._get_norm(
            [p for p in parameters if p.grad is not None], lambda p: p.grad.data
        )
        log_action(total_norm, label)

    def _log_weight_normal(self, parameters: Generator, label: str, log_action=None):
        total_norm = self._get_norm(parameters, lambda p: p.data)
        log_action(total_norm, label)

    def _track_optimizer_log(self, tag: str, value: float):
        prev = self._opt_log_max.get(tag, float('-inf'))
        self._opt_log_max[tag] = prev if prev > value else value

    def flush_optimizer_logs(self, global_step: int):
        if not self._opt_log_max:
            return
        if self.log_writer is None:
            self._opt_log_max.clear()
            return
        for tag, value in self._opt_log_max.items():
            self.log_writer.add_scalar(tag, value, global_step)
        self._opt_log_max.clear()

    def notify_step(self):
        self._steps_since_optimizer += 1
        self.lr_steering.apply_steering_if_necessary(self.lr_schedulers)

    def _get_norm(self, parameters: Generator, param_type):
        total_norm = 0
        skipped = False
        for p in parameters:
            if _is_opaque_weight(p):
                skipped = True
                continue
            param = param_type(p)
            total_norm += self._calculate_norm(param, p)
        if skipped:
            self._note_opaque_weights()
        total_norm = total_norm ** (1.0 / 2)
        return total_norm

    def _note_opaque_weights(self):
        """One-time explanation for weights left out of the norm curves.

        QLoRA runs (bd EveryDream2trainer-1qe): the backbone arrives as torchao
        tensor subclasses or bitsandbytes packed codes. ``Int8Tensor.norm()`` is a
        hard ``NotImplementedError`` (aten.linalg_vector_norm has no torchao
        dispatch) and a bnb code tensor's norm would be a meaningless finite
        number, so neither is measurable as stored. Nothing is lost: a QLoRA
        backbone is frozen, so its weight norm is a constant, while the LoRA
        deltas and gradients that actually train are plain tensors and stay logged.
        """
        if self._opaque_weights_noted:
            return
        self._opaque_weights_noted = True
        logging.info(
            f" {Fore.YELLOW}* Weight-norm logging skips quantized backbone weights "
            f"(torchao/bnb storage has no readable norm; the frozen base is "
            f"constant anyway). LoRA weight and gradient norms are logged as usual."
            f"{Style.RESET_ALL}"
        )

    def _calculate_norm(self, param, p):
        if param is not None:
            return param.norm(2).item() ** 2
        else:
            return 0.0

    def _should_do_grad_accum_step(self, step, global_step):
        return (global_step + 1) % self.grad_accum == 0 or (
            (global_step // self.epoch_len) == self.max_epochs - 1
            and (step == self.epoch_len - 1)
        )

    def will_do_grad_accum_step(self, step, global_step):
        return self._should_do_grad_accum_step(step, global_step)

    def backward(self, loss: torch.Tensor | list[torch.Tensor]):
        loss_scaled_if_necessary = (
            loss if self.scaler is None else self.scaler.scale(loss)
        )
        loss_scaled_if_necessary.backward()

    def register_unet_nan_hooks_full(self):
        def detailed_nan_hook(module, grad_input, grad_output, name: str = "unknown"):
            module_name = f"{name}({module.__class__.__name__})"

            # Check what's coming FROM the next layer (flowing backward)
            grad_out_has_nan_or_inf = False
            if grad_output is not None:
                for i, grad in enumerate(grad_output):
                    if grad is not None and (
                        torch.isnan(grad).any() or torch.isinf(grad).any()
                    ):
                        grad_out_has_nan_or_inf = True
                        print(
                            f"  ⬅️  NaN/inf in grad_output[{i}] flowing INTO {module_name}"
                        )
                        print(
                            f"      shape: {grad.shape}, has NaN: {torch.isnan(grad).sum().item()}/{grad.numel()} inf: {torch.isinf(grad).sum().item()}/{grad.numel()}"
                        )

            # Check what THIS layer produces (flowing backward to previous layer)
            grad_in_has_nan_or_inf = False
            if grad_input is not None:
                for i, grad in enumerate(grad_input):
                    if grad is not None and (
                        torch.isnan(grad).any() or torch.isinf(grad).any()
                    ):
                        # This layer CREATED the NaN if input is clean but output has NaN
                        # Only log this once
                        if not grad_in_has_nan_or_inf and not grad_out_has_nan_or_inf:
                            print(
                                f"🔴 ORIGIN: {module_name} created NaN/inf during its backward pass!"
                            )
                        grad_in_has_nan_or_inf = True

                        print(
                            f"  ➡️  NaN/inf in grad_input[{i}] flowing OUT OF {module_name}"
                        )
                        print(
                            f"      shape: {grad.shape}, has NaN: {torch.isnan(grad).sum().item()}/{grad.numel()} inf: {torch.isinf(grad).sum().item()}/{grad.numel()}"
                        )

        for name, module in self.unet.named_modules():
            if type(module) is UNet2DConditionModel:
                continue
            # print(f"registering detailed NaN hook for {name} ({module.__class__.__name__})")
            # pass name to hook by making a partial
            hook_with_module_name = partial(detailed_nan_hook, name=name)
            module.register_full_backward_hook(hook_with_module_name)

    def register_unet_nan_hooks_simple(self):
        # Register hooks to catch where NaN first appears
        def check_nan_hook(module, grad_input, grad_output, name):
            for i, grad in enumerate(grad_output):
                if grad is not None and (
                    torch.isnan(grad).any() or torch.isinf(grad).any()
                ):
                    print(
                        f"NaN/Inf detected after {name}({module.__class__.__name__}) backward (hooked)"
                    )

        for name, module in self.unet.named_modules():
            if type(module) is not UNet2DConditionModel:
                continue
            module.register_backward_hook(partial(check_nan_hook, name=name))

    def unet_grads_have_inf_or_nan(self, log_hint: str) -> bool:
        # check for inf/nan in unet gradients
        has_inf_or_nan = False
        for name, p in self.unet.named_parameters():
            if p.grad is not None:
                grad_data = p.grad.data
                if torch.isinf(grad_data).any() or torch.isnan(grad_data).any():
                    logging.error(
                        f"** {log_hint}: inf or NaN detected in UNet gradient for parameter: {name}. min: {grad_data.min()}, max: {grad_data.max()}"
                    )
                    has_inf_or_nan = True
        return has_inf_or_nan

    def check_for_inf_or_nan(self, tv: "TrainingVariables", log_hint: str):
        if self.unet_grads_have_inf_or_nan(log_hint):
            logging.error("InF or NaN detected in unet grads - dumping training vars:")
            logging.error(f" - Timesteps: {tv.accumulated_timesteps}")
            logging.error(f" - Paths: {tv.accumulated_pathnames}")
            logging.error(f" - Captions: {tv.accumulated_captions}")
            logging.error(f" - Accumulated loss: {tv.accumulated_loss}")
            logging.error(f"Global step: {tv.global_step}")
            raise InfOrNanException("** inf or NaN detected in UNet gradients")

    def step_optimizer(self, global_step, tv: "TrainingVariables", log_data: 'LogData'):
        if self.scaler is not None:
            for optimizer in self.optimizers:
                self.scaler.unscale_(optimizer)

        # ── Delayed freeze for Self-Flow MLP ─────────────────────────────────
        if (self.self_flow_freeze_steps > 0
                and global_step >= self.self_flow_freeze_steps
                and self.optimizer_self_flow_proj is not None
                and not getattr(self, '_self_flow_proj_frozen', False)):
            for pg in self.optimizer_self_flow_proj.param_groups:
                for p in pg["params"]:
                    p.requires_grad_(False)
            self._self_flow_proj_frozen = True
            logging.info(
                f"Self-Flow: frozen MLP projection head at global_step {global_step}"
            )

        # Guard: skip weight update if this rank contributed no gradients this step.
        # This happens when another rank's MAX vote forced a collective step but this
        # rank had not yet accumulated enough images (or is_final_step fired early).
        if tv.backwarded_images_count == 0:
            self.zero_grad(set_to_none=True)
            return

        if self.log_grad_norm:
            with torch.no_grad():
                self._track_optimizer_log(
                    "optimizer/unet_grad_norm_pre_clip",
                    _get_grad_norm(self.unet.parameters()),
                )
                if self.optimizer_te is not None:
                    self._track_optimizer_log(
                        "optimizer/te_grad_norm_pre_clip",
                        _get_grad_norm(self.text_encoder.parameters()),
                    )
                    if self.text_encoder_2 is not None:
                        self._track_optimizer_log(
                            "optimizer/te2_grad_norm_pre_clip",
                            _get_grad_norm(self.text_encoder_2.parameters()),
                        )

        if self.clip_grad_norm:
            torch.nn.utils.clip_grad_norm_(
                parameters=self.unet.parameters(), max_norm=self.clip_grad_norm
            )
            if self.optimizer_te is not None:
                torch.nn.utils.clip_grad_norm_(
                    parameters=self.text_encoder.parameters(),
                    max_norm=self.clip_grad_norm,
                )
                if self.text_encoder_2 is not None:
                    torch.nn.utils.clip_grad_norm_(
                        parameters=self.text_encoder_2.parameters(),
                        max_norm=self.clip_grad_norm,
                    )
            if self.log_grad_norm:
                with torch.no_grad():
                    self._track_optimizer_log(
                        "optimizer/unet_grad_norm_post_clip",
                        _get_grad_norm(self.unet.parameters()),
                    )
                    if self.optimizer_te is not None:
                        self._track_optimizer_log(
                            "optimizer/te_grad_norm_post_clip",
                            _get_grad_norm(self.text_encoder.parameters()),
                        )
                        if self.text_encoder_2 is not None:
                            self._track_optimizer_log(
                                "optimizer/te2_grad_norm_post_clip",
                                _get_grad_norm(self.text_encoder_2.parameters()),
                            )

        if self.log_grad_norm:
            if self.optimizer_unet is not None:
                _log_grad_norms(self.optimizer_unet, self._track_optimizer_log, optimizer_name='unet', global_step=None)
            if self.optimizer_te is not None:
                _log_grad_norms(self.optimizer_te, self._track_optimizer_log, optimizer_name='te', global_step=None)

        if self.scaler is None:
            for optimizer in self.optimizers:
                optimizer.step()
        else:
            for optimizer in self.optimizers:
                self.scaler.step(optimizer)
            self.scaler.update()
        self.num_optimizer_steps += 1

        #smoothing_alpha = 0.5 # 0-1, higher = smoother
        #self.optimizer_step_interval = self.optimizer_step_interval * smoothing_alpha + (global_step - self.last_optimizer_step_gs) * (1-smoothing_alpha)
        #self.last_optimizer_step_gs = global_step
        if self.apply_grad_scaler_step_tweaks:
            self._update_grad_scaler()

        if self.log_grad_norm and self.log_writer:
            log_action = lambda n, label: self._track_optimizer_log(label, n)
            with torch.no_grad():
                if self.is_training_unet:
                    self._log_gradient_normal(
                        self.unet.parameters(), "optimizer/unet_grad_norm", log_action
                    )
                    self._log_weight_normal(
                        self.unet.parameters(), "optimizer/unet_weight_norm", log_action
                    )
                if self.is_training_te:
                    self._log_gradient_normal(
                        self.text_encoder.parameters(), "optimizer/te_grad_norm", log_action
                    )
                    self._log_weight_normal(
                        self.text_encoder.parameters(),
                        "optimizer/te_weight_norm",
                        log_action,
                    )
                    if self.text_encoder_2 is not None:
                        self._log_gradient_normal(
                            self.text_encoder_2.parameters(),
                            "optimizer/te2_grad_norm",
                            log_action,
                        )
                        self._log_weight_normal(
                            self.text_encoder_2.parameters(),
                            "optimizer/te2_weight_norm",
                            log_action,
                        )

        # collect grad stats
        for name, param in self.unet.named_parameters():
            if param.grad is not None:
                param_grad_norm = param.grad.norm().item()
                param_weight_norm = param.data.norm().item()
                log_data.grad_norms[name].append(
                    param_grad_norm
                )
                log_data.grad_weight_ratios[name].append(
                    param_grad_norm / (param_weight_norm + 1e-8)
                )

        if self.progressive_unlock:
            self.progressive_unlock.step(global_step)

        self.zero_grad(set_to_none=True)

        for _ in range(self._steps_since_optimizer):
            for scheduler in self.lr_schedulers:
                scheduler.step()
        self._steps_since_optimizer = 0

    def zero_grad(self, set_to_none=False):
        for optimizer in self.optimizers:
            optimizer.zero_grad(set_to_none=set_to_none)

    def get_scale(self):
        if self.scaler is None:
            return 1
        return self.scaler.get_scale()

    def get_unet_lr(self):
        """
        Returns dict of learning rates keyed by tag name.
        Single param group: {"lr unet": <value>}
        Multiple param groups: {"lr unet <group_name>": <value>, ...}
        """
        if self.optimizer_unet is None:
            return {}

        param_groups = self.optimizer_unet.param_groups
        if len(param_groups) == 1:
            # Single param group - use simple key for backward compatibility
            return {"lr unet": param_groups[0]["lr"]}
        else:
            # Multiple param groups - include group name in key
            return {
                f"lr unet {pg.get('name', f'group_{idx}')}": pg["lr"]
                for idx, pg in enumerate(param_groups[:10]) # limit to 10 groups to avoid excessive logging
            }

    def get_textenc_lr(self):
        return (
            self.optimizer_te.param_groups[0]["lr"]
            if self.optimizer_te is not None
            else 0
        )

    def save(self, ckpt_path: str):
        """
        Saves the optimizer states to path
        """
        self._save_optimizer(
            self.optimizer_te,
            os.path.join(ckpt_path, OPTIMIZER_TE_STATE_FILENAME),
            optimizer_type=self.te_config["optimizer"],
        ) if self.optimizer_te is not None else None
        self._save_optimizer(
            self.optimizer_unet,
            os.path.join(ckpt_path, OPTIMIZER_UNET_STATE_FILENAME),
            optimizer_type=self.base_config["optimizer"],
        ) if self.optimizer_unet is not None else None
        self._save_optimizer(
            self.scaler, os.path.join(ckpt_path, SCALER_STATE_FILENAME), "scaler"
        ) if self.scaler is not None else None
        self._save_optimizer(
            self.optimizer_self_flow_proj,
            os.path.join(ckpt_path, OPTIMIZER_SELF_FLOW_PROJ_STATE_FILENAME),
            optimizer_type="adamw",
        ) if self.optimizer_self_flow_proj is not None else None

    def load(self, ckpt_path: str):
        """
        Loads the optimizer states from path
        """
        # If ckpt_path is a file (e.g. transformer.safetensors), use its parent directory
        if not os.path.isdir(ckpt_path):
            ckpt_path = os.path.dirname(ckpt_path)
        te_optimizer_state_path = os.path.join(ckpt_path, OPTIMIZER_TE_STATE_FILENAME)
        unet_optimizer_state_path = os.path.join(
            ckpt_path, OPTIMIZER_UNET_STATE_FILENAME
        )
        scaler_state_path = os.path.join(ckpt_path, SCALER_STATE_FILENAME)
        if (
            os.path.exists(te_optimizer_state_path)
            and self.optimizer_te is not None
        ):
            self._load_optimizer(
                self.optimizer_te,
                te_optimizer_state_path,
                expected_type=self.te_config["optimizer"],
                log_label="text encoder optimizer state"
            )
        if self.optimizer_unet is not None and not os.path.exists(unet_optimizer_state_path):
            logging.warning(f"{Fore.LIGHTYELLOW_EX} No unet optimizer state at {unet_optimizer_state_path}; starting fresh{Style.RESET_ALL}")
        if (
            os.path.exists(unet_optimizer_state_path)
            and self.optimizer_unet is not None
        ):
            self._load_optimizer(
                self.optimizer_unet,
                unet_optimizer_state_path,
                expected_type=self.base_config["optimizer"],
                log_label="unet optimizer state"
            )
        if os.path.exists(scaler_state_path) and self.scaler is not None:
            self._load_optimizer(
                self.scaler,
                scaler_state_path,
                expected_type="scaler",
                log_label="grad scaler state"
            )
        proj_state_path = os.path.join(ckpt_path, OPTIMIZER_SELF_FLOW_PROJ_STATE_FILENAME)
        if os.path.exists(proj_state_path) and self.optimizer_self_flow_proj is not None:
            self._load_optimizer(
                self.optimizer_self_flow_proj,
                proj_state_path,
                expected_type="adamw",
                log_label="self-flow projection head optimizer state"
            )

    def create_optimizers(
        self,
        args,
        text_encoder_params: list[tuple[str, torch.nn.Parameter]], # named parameters
        unet_params: list[tuple[str, torch.nn.Parameter]]  # named parameters
    ):
        """
        creates optimizers from config and args for unet and text encoder
        returns (optimizer_te, optimizer_unet)
        """

        if args.disable_textenc_training:
            # Even with TE training disabled, plugins (e.g. textual inversion) may
            # inject trainable parameters into text_encoder_params. Create a TE
            # optimizer for those params only.
            if text_encoder_params:
                optimizer_te = self._create_optimizer(
                    "text encoder (plugin params)", args, self.te_config, text_encoder_params
                )
            else:
                optimizer_te = None
        else:
            optimizer_te = self._create_optimizer(
                "text encoder", args, self.te_config, text_encoder_params
            )
        if args.disable_unet_training:
            optimizer_unet = None
        else:
            optimizer_unet = self._create_optimizer(
                "unet", args, self.base_config, unet_params
            )

        return optimizer_te, optimizer_unet

    def get_final_optimizer_configs(self, args, global_optimizer_config):
        """
        defaults and overrides based on priority
        cli LR arg will override LR for both unet and text encoder for legacy reasons
        """
        base_config = global_optimizer_config.get("base")
        te_config = global_optimizer_config.get("text_encoder_overrides", {})

        if args.lr_decay_steps is None or args.lr_decay_steps < 1:
            # sets cosine so the zero crossing is past the end of training, this results in a terminal LR that is about 25% of the nominal LR
            total_steps = self.epoch_len * args.max_epochs
            if args.max_steps is not None:
                total_steps = min(args.max_steps, total_steps)
            args.lr_decay_steps = int(total_steps * args.auto_decay_steps_multiplier)
            print(
                "total_steps:", total_steps, " -> lr_decay_steps:", args.lr_decay_steps
            )

        if args.lr_warmup_steps is None:
            # set warmup to 10% of decay, if decay was autoset to 150% of max epochs then warmup will end up about 15% of max epochs
            args.lr_warmup_steps = int(args.lr_decay_steps / 10)

        if args.lr_advance_steps is None:
            args.lr_advance_steps = 0

        te_config["lr"] = te_config.get("lr", None) or base_config["lr"]
        if args.lr is not None:
            # override for legacy support reasons
            # preserve TE ratio
            te_lr_ratio = te_config["lr"] / base_config["lr"]
            base_config["lr"] = args.lr
            te_config["lr"] = args.lr * te_lr_ratio

        base_config["lr_end"] = (
            base_config.get("lr_end", args.lr_end) or base_config["lr"] / 100.0
        )

        base_config["optimizer"] = base_config.get("optimizer", None) or "adamw8bit"

        base_config["lr_decay_steps"] = (
            base_config.get("lr_decay_steps", None) or args.lr_decay_steps
        )
        base_config["lr_scheduler"] = (
            base_config.get("lr_scheduler", None) or args.lr_scheduler
        )
        base_config["lr_warmup_steps"] = (
            base_config.get("lr_warmup_steps", None) or args.lr_warmup_steps
        )
        base_config["lr_decay_steps"] = (
            base_config.get("lr_decay_steps", None) or args.lr_decay_steps
        )
        base_config["lr_advance_steps"] = (
            base_config.get("lr_advance_steps", None) or args.lr_advance_steps
        )
        base_config["lr_scheduler"] = (
            base_config.get("lr_scheduler", None) or args.lr_scheduler
        )
        base_config["lr_num_restarts"] = (
            base_config.get("lr_num_restarts", None) or args.lr_num_restarts
        )

        te_config["optimizer"] = (
            te_config.get("optimizer", None) or base_config["optimizer"]
        )
        te_config["lr_scheduler"] = (
            te_config.get("lr_scheduler", None) or base_config["lr_scheduler"]
        )
        te_config["lr_warmup_steps"] = (
            te_config.get("lr_warmup_steps", None) or base_config["lr_warmup_steps"]
        )
        te_config["lr_advance_steps"] = (
            te_config.get("lr_advance_steps", None) or base_config["lr_advance_steps"]
        )
        te_config["lr_decay_steps"] = (
            te_config.get("lr_decay_steps", None) or base_config["lr_decay_steps"]
        )
        te_config["weight_decay"] = (
            te_config.get("weight_decay", None) or base_config["weight_decay"]
        )
        te_config["betas"] = te_config.get("betas", None) or base_config["betas"]
        te_config["epsilon"] = te_config.get("epsilon", None) or base_config["epsilon"]

        return te_config, base_config

    def create_lr_schedulers(self, args, optimizer_config):
        unet_config = optimizer_config["base"]
        te_config = optimizer_config.get("text_encoder_overrides", {})

        ret_val = []

        if self.optimizer_te is not None:
            lr_scheduler = get_scheduler(
                te_config.get("lr_scheduler", args.lr_scheduler),
                optimizer=self.optimizer_te,
                num_warmup_steps=int(
                    te_config.get("lr_warmup_steps", None)
                    or unet_config.get("lr_warmup_steps", 0)
                ),
                num_training_steps=int(
                    te_config.get("lr_decay_steps", None)
                    or unet_config.get("lr_decay_steps", 1e9)
                ),
            )
            ret_val.append(lr_scheduler)

        if self.optimizer_unet is not None:
            unet_config = optimizer_config["base"]

            if unet_config["lr_scheduler"] == "polynomial":
                num_restarts = unet_config.get("lr_num_restarts", 1)
                if num_restarts != 1 and args.auto_decay_steps_multiplier != 1:
                    raise ValueError(
                        "Cannot use lr_num_restarts != 1 with --auto_decay_steps_multiplier != 1 when using polynomial LR scheduler"
                    )
                if num_restarts < 1:
                    raise ValueError(
                        "Must have >=1 (re)starts for polynomial LR scheduler"
                    )
                lr_scheduler = _get_polynomial_decay_schedule_with_warmup_adj(
                    optimizer=self.optimizer_unet,
                    lr_init=unet_config["lr"],
                    lr_end=unet_config.get("lr_end", unet_config["lr"] / 100.0),
                    power=unet_config.get("power", 2),
                    num_cycles=num_restarts,
                    num_warmup_steps=int(unet_config["lr_warmup_steps"]),
                    num_training_steps=int(unet_config["lr_decay_steps"]),
                )
            elif unet_config["lr_scheduler"] == "findlr":
                lr_scheduler = _get_findlr_scheduler(
                    optimizer=self.optimizer_unet,
                    base_lr=unet_config.get("lr", unet_config["lr"] * 10.0),
                    min_lr=unet_config.get("lr_end", unet_config["lr"] / 100.0),
                    num_warmup_steps=int(unet_config["lr_warmup_steps"]),
                )
            else:
                lr_scheduler = get_scheduler(
                    unet_config["lr_scheduler"],
                    optimizer=self.optimizer_unet,
                    num_warmup_steps=int(unet_config["lr_warmup_steps"]),
                    num_training_steps=int(unet_config["lr_decay_steps"]),
                    num_cycles=int(unet_config.get("lr_num_restarts", 3)),
                )
            for i in range(unet_config["lr_advance_steps"]):
                lr_scheduler.step()
            ret_val.append(lr_scheduler)
        return ret_val

    def _update_grad_scaler(self):
        if self.scaler is None:
            return

        factor = None
        interval = None
        if self.num_optimizer_steps >= 500:
            factor = 1.8
            interval = 100
        elif self.num_optimizer_steps >= 1000:
            factor = 1.6
            interval = 200
        elif self.num_optimizer_steps >= 2000:
            factor = 1.3
            interval = 500
        elif self.num_optimizer_steps >= 4000:
            factor = 1.15
            interval = 2000
        if factor is not None and self.scaler.get_growth_factor() != factor:
            logging.info(f"* Adjusting grad scaler growth factor to {factor} after {self.num_optimizer_steps} optimizer steps; next update interval {interval} optimizer steps")
            self.scaler.set_growth_factor(factor)
            self.scaler.set_backoff_factor(1 / factor)
            self.scaler.set_growth_interval(interval)


    @staticmethod
    def _save_optimizer(optimizer, path: str, optimizer_type: str):
        """
        Saves the optimizer state to specific path/filename
        """
        try:
            torch.save(
                {
                    "optimizer_type": optimizer_type,
                    "state_dict": optimizer.state_dict(),
                },
                path,
            )
        except RuntimeError:
            logging.warning(f"  Saving optimizer state to {path} failed, deleting")
            if os.path.exists(path):
                os.unlink(path)

    @staticmethod
    def _reconcile_optimizer_state_dict(state_dict: dict, optimizer: torch.optim.Optimizer) -> dict:
        """
        Reconcile a loaded optimizer state dict with the current optimizer's parameter groups.
        If any saved parameter group has a different number of parameters than the corresponding
        optimizer group, that group's optimizer state is discarded (reset to empty) so that
        load_state_dict() does not raise a size-mismatch error.
        """
        opt_groups = optimizer.param_groups
        saved_groups = state_dict.get("param_groups", [])

        if len(opt_groups) != len(saved_groups):
            logging.warning(
                f"{Fore.LIGHTYELLOW_EX}loaded state dict has {len(saved_groups)} parameter groups "
                f"but optimizer has {len(opt_groups)}; truncating to first {len(opt_groups)} group(s)."
                f"{Style.RESET_ALL}"
            )
            saved_groups = saved_groups[:len(opt_groups)]
            state_dict = dict(state_dict)
            state_dict["param_groups"] = saved_groups

        mismatched = {
            i for i, (og, sg) in enumerate(zip(opt_groups, saved_groups))
            if len(og["params"]) != len(sg["params"])
        }

        if not mismatched:
            return state_dict  # nothing to fix

        logging.warning(
            f"{Fore.LIGHTYELLOW_EX}Optimizer parameter group size mismatch in groups "
            f"{sorted(mismatched)}; discarding their saved states and continuing.{Style.RESET_ALL}"
        )

        # Rebuild state and param_groups with contiguous sequential IDs.
        # PyTorch state_dict param IDs are simply 0-based integers assigned across all groups
        # in order.  We reassign them to keep things consistent after dropping/replacing groups.
        old_state = state_dict["state"]
        new_state = {}
        new_groups = []
        next_id = 0

        for i, (opt_g, saved_g) in enumerate(zip(opt_groups, saved_groups)):
            n = len(opt_g["params"])
            new_ids = list(range(next_id, next_id + n))
            next_id += n

            new_group = {k: v for k, v in saved_g.items() if k != "params"}
            new_group["params"] = new_ids
            new_groups.append(new_group)

            if i not in mismatched:
                # Remap old param IDs -> new param IDs, carrying over saved state
                for old_id, new_nid in zip(saved_g["params"], new_ids):
                    if old_id in old_state:
                        new_state[new_nid] = old_state[old_id]
            # Mismatched groups get no state entries -> fresh optimizer state for those params

        return {"state": new_state, "param_groups": new_groups}

    @staticmethod
    def _summarize_optimizer_state(optimizer: torch.optim.Optimizer) -> tuple[int, int, float]:
        """
        Returns (params_with_state, total_params, l2 norm over all floating-point
        state tensors except 'step'). A real resumed state has nonzero moments.
        """
        total_params = sum(len(g["params"]) for g in optimizer.param_groups)
        params_with_state = 0
        sum_sq = 0.0
        for param_state in optimizer.state.values():
            if not param_state:
                continue
            params_with_state += 1
            for key, value in param_state.items():
                if hasattr(value, 'dequantize'):
                    value = value.dequantize()
                if key != "step" and torch.is_tensor(value) and value.is_floating_point():
                    # Dequantize torchao quantized optimizer states before norm computation
                    sum_sq += value.detach().float().pow(2).sum().item()
        return params_with_state, total_params, sum_sq ** 0.5

    @staticmethod
    def _log_loaded_state_summary(optimizer: torch.optim.Optimizer, log_label: str):
        with_state, total, norm = EveryDreamOptimizer._summarize_optimizer_state(optimizer)
        message = f"  {log_label}: {with_state}/{total} params have state, state norm {norm:.4g}"
        if with_state == 0 or norm == 0.0:
            logging.warning(f"{Fore.LIGHTYELLOW_EX}{message} -- loaded state is EMPTY/ZERO, resume had no effect{Style.RESET_ALL}")
        else:
            logging.info(message)

    @staticmethod
    def _load_optimizer(
        optimizer: torch.optim.Optimizer, path: str, expected_type: str = None, log_label="optimizer state"
    ):
        """
        Loads the optimizer state to an Optimizer object
        optimizer: torch.optim.Optimizer
        path: .pt file
        """
        try:
            state_dict = torch.load(path)
            if "optimizer_type" in state_dict:
                optimizer_type = state_dict["optimizer_type"]
                if expected_type is not None and optimizer_type != expected_type:
                    logging.warning(
                        f"{Fore.LIGHTYELLOW_EX}**Loaded optimizer type in {path} is {optimizer_type} but we expect {expected_type} - skipping optimizer load{Style.RESET_ALL}"
                    )
                    return
                state_dict = state_dict["state_dict"]
            state_dict = EveryDreamOptimizer._reconcile_optimizer_state_dict(state_dict, optimizer)
            optimizer.load_state_dict(state_dict)
            logging.info(f" Loaded {log_label} from {path}")
        except Exception as e:
            logging.warning(
                f"{Fore.LIGHTYELLOW_EX}**Failed to load optimizer state from {path}, optimizer state will not be loaded, \n * Exception: {e}{Style.RESET_ALL}"
            )
            pass
        try:
            if isinstance(optimizer, torch.optim.Optimizer):
                EveryDreamOptimizer._log_loaded_state_summary(optimizer, log_label)
        except Exception as e:
            logging.warning(
                f"{Fore.LIGHTYELLOW_EX}** Optimizer state loaded ok but unable to log details: {repr(e)}{Style.RESET_ALL}"
            )
            pass

    def _create_optimizer(
        self, label, args, local_optimizer_config, parameters: list[tuple[str, torch.nn.Parameter]]
    ):
        """
        parameters is always a dict:
        - Single group: {"default": [(name, param), ...]}
        - Multi-group: {"cross_attention": [...], "self_attention": [...], ...}
        """
        betas = BETAS_DEFAULT
        epsilon = EPSILON_DEFAULT
        weight_decay = WEIGHT_DECAY_DEFAULT
        import bitsandbytes as bnb

        opt_class = bnb.optim.AdamW8bit
        optimizer = None

        default_lr = 1e-6
        curr_lr = args.lr
        d0 = args.lr_d0
        d_coef = 1.0    
        decouple = True  # seems bad to turn off, dadapt_adam only
        momentum = 0.0  # dadapt_sgd
        no_prox = False  # ????, dadapt_adan
        use_bias_correction = True  # suggest by prodigy github
        growth_rate = float("inf")  # dadapt various, no idea what a sane default is
        safeguard_warmup = True  # per recommendation from prodigy documentation

        optimizer_name = None
        if local_optimizer_config is not None:
            betas = local_optimizer_config.get("betas", betas)
            epsilon = local_optimizer_config.get("epsilon", epsilon)
            weight_decay = local_optimizer_config.get("weight_decay", weight_decay)
            no_prox = local_optimizer_config.get("no_prox", False)
            optimizer_name = local_optimizer_config.get("optimizer", "adamw8bit")
            curr_lr = local_optimizer_config.get("lr", curr_lr)
            d0 = local_optimizer_config.get("d0", d0)
            d_coef = local_optimizer_config.get("d_coef", d_coef)
            decouple = local_optimizer_config.get("decouple", decouple)
            momentum = local_optimizer_config.get("momentum", momentum)
            growth_rate = local_optimizer_config.get("growth_rate", growth_rate)
            safeguard_warmup = local_optimizer_config.get(
                "safeguard_warmup", safeguard_warmup
            )

        if optimizer_name is None or optimizer_name == "adamw8bit":
            if not self.use_grad_scaler and self.unet.dtype != torch.bfloat16:
                logging.warning(
                    f"{Fore.YELLOW}** Using AdamW8bit without grad scaler on anything other than bfloat16 model dtype is not recommended.{Style.RESET_ALL}"
                )

        if curr_lr is None:
            curr_lr = default_lr
            logging.warning(f"No LR setting found, defaulting to {default_lr}")

        if args.optimizer_progressive_unlock:
            param_groups = []
            logging.info("* Progressive unlock is enabled, no param groups")
        else:
            param_groups = self.param_group_builder.build_param_groups(parameters=parameters)
            ramp_values = getattr(args, 'lr_block_ramps', None)
            if ramp_values:
                from optimizer.per_unet_layer_scales import apply_block_ramps, parse_lr_block_ramps
                ramp_blockwise = parse_lr_block_ramps(ramp_values)
                param_groups = apply_block_ramps(param_groups, parameters, ramp_blockwise, betas, weight_decay)
            logging.info("* Optimizer param groups:")
            for pg in param_groups:
                print(f"   - {pg.get('name', '<none>')}: {len(pg['params'])} params, lr: {pg['lr']}, betas: {pg['betas']}, weight_decay: {pg['weight_decay']}")

        param_groups.insert(0, {"name": "_base_lr", "params": [], "lr": curr_lr, "betas": betas, "weight_decay": weight_decay})

        if optimizer_name:
            optimizer_name = optimizer_name.lower()

            if optimizer_name == "adamw8bit_torchao":
                import torchao
                opt_class = torchao.optim.AdamW8bit
                optimizer = opt_class(param_groups, bf16_stochastic_round=True)

            if optimizer_name == "lion":
                from lion_pytorch import Lion

                opt_class = Lion
                optimizer = opt_class(param_groups)
            elif optimizer_name == "lion8bit":
                from bitsandbytes.optim import Lion8bit

                opt_class = Lion8bit
                for g in param_groups:
                    g.update({"percentile_clipping": 100, "min_8bit_size": 4096})
                optimizer = opt_class(param_groups)

            elif optimizer_name == "prodigy":
                from prodigyopt import Prodigy

                opt_class = Prodigy
                optimizer = opt_class(param_groups, d0=d0, d_coef=d_coef, growth_rate=growth_rate, safeguard_warmup=safeguard_warmup, use_bias_correction=use_bias_correction)
            elif optimizer_name == "adamw":
                opt_class = torch.optim.AdamW
            if "dowg" in optimizer_name:
                # coordinate_dowg, scalar_dowg require no additional parameters. Epsilon is overrideable but is unnecessary in all stable diffusion training situations.
                import dowg

                if optimizer_name == "coordinate_dowg":
                    opt_class = dowg.CoordinateDoWG
                elif optimizer_name == "scalar_dowg":
                    opt_class = dowg.ScalarDoWG
                else:
                    raise ValueError(
                        f"Unknown DoWG optimizer {optimizer_name}. Available options are 'coordinate_dowg' and 'scalar_dowg'"
                    )
            elif optimizer_name in ["dadapt_adam", "dadapt_lion", "dadapt_sgd"]:
                import dadaptation

                if curr_lr < 1e-4:
                    logging.warning(
                        f"{Fore.YELLOW} LR, {curr_lr}, is very low for Dadaptation.  Consider reviewing Dadaptation documentation, but proceeding anyway.{Style.RESET_ALL}"
                    )
                if weight_decay < 1e-3:
                    logging.warning(
                        f"{Fore.YELLOW} Weight decay, {weight_decay}, is very low for Dadaptation.  Consider reviewing Dadaptation documentation, but proceeding anyway.{Style.RESET_ALL}"
                    )

                if optimizer_name == "dadapt_adam":
                    opt_class = dadaptation.DAdaptAdam
                    for g in param_groups:
                        g.update(
                            {
                                "eps": epsilon,  # unused for dadapt_adam
                                "d0": d0,
                                "log_every": args.log_step,
                                "growth_rate": growth_rate,
                                "decouple": decouple,
                            }
                        )
                    optimizer = opt_class(param_groups)
                elif optimizer_name == "dadapt_adan":
                    opt_class = dadaptation.DAdaptAdan
                    for g in param_groups:
                        g.update(
                            {
                                "no_prox": no_prox,
                                "eps": epsilon,
                                "d0": d0,
                                "log_every": args.log_step,
                                "growth_rate": growth_rate,
                            }
                        )
                    optimizer = opt_class(param_groups)
                elif optimizer_name == "dadapt_lion":
                    opt_class = dadaptation.DAdaptLion
                    for g in param_groups:
                        g.update(
                            {
                                "eps": epsilon,
                                "d0": d0,
                                "log_every": args.log_step,
                            }
                        )
                    optimizer = opt_class(param_groups)
                elif optimizer_name == "dadapt_sgd":
                    opt_class = dadaptation.DAdaptSGD
                    for g in param_groups:
                        g.update(
                            {
                                "momentum": momentum,
                                "d0": d0,
                                "log_every": args.log_step,
                                "growth_rate": growth_rate,
                            }
                        )
                    optimizer = opt_class(param_groups)
            elif optimizer_name == "adacoor":
                from optimizer.adacoor import AdaCoor

                opt_class = AdaCoor
                for g in param_groups:
                    g.update(
                        {
                            "eps": epsilon,
                        }
                    )
                optimizer = opt_class(param_groups)

        if not optimizer:
            for g in param_groups:
                g.update(
                    {
                        "eps": epsilon,
                        "amsgrad": False,
                    }
                )
            optimizer = opt_class(param_groups)

        log_optimizer(label, optimizer, betas, epsilon, weight_decay, curr_lr)
        return optimizer

    def _get_module_component_layer_names(
        self, unet, module_name, component_name
    ) -> Generator[str, None, None]:
        for name, module in unet.named_modules():
            if f".{module_name}." in name and f".{component_name}" in name:
                yield name

    def _get_cross_attention_layer_names(
        self, unet, cross_attention_dim_to_find: int
    ) -> Generator[str, None, None]:
        for name, module in unet.named_modules():
            # Look for cross-attention modules (typically attn2 but let's not guess)
            if (
                "attn" in name.lower()
                and (
                    hasattr(module, "to_q")
                    and hasattr(module, "to_k")
                    and hasattr(module, "to_v")
                )
                and (module.cross_attention_dim == cross_attention_dim_to_find)
            ):
                yield name

    def _get_attention_norm2_layer_names(self, unet) -> Generator[str, None, None]:
        for name, module in unet.named_modules():
            if ".attentions." in name.lower() and ".norm2" in name.lower():
                yield name

    def _get_attention_norm3_layer_names(self, unet) -> Generator[str, None, None]:
        for name, module in unet.named_modules():
            if ".attentions." in name.lower() and ".norm3" in name.lower():
                yield name

    def _get_attention_feedforward_layer_names(
        self, unet
    ) -> Generator[str, None, None]:
        for name, module in unet.named_modules():
            if ".attentions." in name.lower() and ".ff" in name.lower():
                yield name

    def _get_upearly_attention_layer_names(
        self, unet, cross_attention_dim: int, cross_attn: bool, self_attn: bool
    ) -> Generator[str, None, None]:
        for name, module in unet.named_modules():
            # Look for self-attention modules (typically attn1 but let's not guess)
            if (
                "attn" in name
                and "up_blocks" in name
                and "up_blocks.3" not in name
                and (
                    hasattr(module, "to_q")
                    and hasattr(module, "to_k")
                    and hasattr(module, "to_v")
                )
            ):
                is_cross = module.cross_attention_dim == cross_attention_dim
                if cross_attn and is_cross:
                    yield name
                elif self_attn and not is_cross:
                    yield name

    def _get_self_attention_layer_names(
        self, unet, cross_attention_dim_to_ignore: int
    ) -> Generator[str, None, None]:
        for name, module in unet.named_modules():
            # Look for self-attention modules (typically attn1 but let's not guess)
            if (
                "attn" in name.lower()
                and (
                    hasattr(module, "to_q")
                    and hasattr(module, "to_k")
                    and hasattr(module, "to_v")
                )
                and (module.cross_attention_dim != cross_attention_dim_to_ignore)
            ):
                yield name

    def _apply_unet_freeze(
        self,
        unet: UNet2DConditionModel,
        unet_freeze_config: dict[str, bool],
        unet_freeze_regex: str | None,
        cross_attention_dim_to_find: int,
    ) -> list[tuple[str, torch.nn.Parameter]]:
        """
        Returns either:
        - A simple chain of parameters (old behavior) if no component LR config
        - A dict with component groups if component LR config is provided
        """

        if unet_freeze_regex is not None:
            if len(unet_freeze_config.keys()) > 0:
                raise ValueError(
                    "Cannot use both --unet_freeze_regex args and unet_freeze_config optimizer.json section at the same time"
                )

            should_freeze = lambda name: _should_freeze_from_regexes(
                unet_freeze_regex, name
            )

        else:
            freeze_prefixes = []
            if unet_freeze_config.get("freeze_in", False):
                freeze_prefixes.extend(
                    ["time_embedding.", "conv_in.", "down_blocks.", "add_embedding."]
                )
            if unet_freeze_config.get("freeze_mid", False):
                freeze_prefixes.extend(["mid_block"])
            if unet_freeze_config.get("freeze_out", False):
                freeze_prefixes.extend(["conv_norm_out.", "conv_out.", "up_blocks."])

            if (
                "unfreeze_cross_attention" in unet_freeze_config
                or "unfreeze_self_attention" in unet_freeze_config
                or "unfreeze_spatial_resnets" in unet_freeze_config
            ):
                raise ValueError(
                    "unfreeze_* options are no longer supported in unet freeze config, please use freeze_* options instead (may be None)"
                )

            cross_attn_layer_names = list(
                self._get_cross_attention_layer_names(
                    unet,
                    cross_attention_dim_to_find=cross_attention_dim_to_find,
                )
            )

            attn_norm2_layer_names = list(
                self._get_module_component_layer_names(unet, "attentions", "norm2")
            )
            attn_norm3_layer_names = list(
                self._get_module_component_layer_names(unet, "attentions", "norm3")
            )
            attn_feedforward_layer_names = list(
                self._get_module_component_layer_names(unet, "attentions", "ff")
            )
            resnets_norm1_layer_names = list(
                self._get_module_component_layer_names(unet, "resnets", "norm1")
            )
            resnets_norm2_layer_names = list(
                self._get_module_component_layer_names(unet, "resnets", "norm2")
            )
            resnets_conv2_layer_names = list(
                self._get_module_component_layer_names(unet, "resnets", "conv2")
            )

            freeze_cross_attn = unet_freeze_config.get("freeze_cross_attention", None)
            if freeze_cross_attn is not None:
                print(
                    f"{'' if freeze_cross_attn else 'un'}freezing cross attention layers:"
                )
                print(cross_attn_layer_names)
            freeze_attn_norm2 = unet_freeze_config.get("freeze_attention_norm2", None)
            if freeze_attn_norm2 is not None:
                print(
                    f"{'' if freeze_attn_norm2 else 'un'}freezing attention norm2 layers:"
                )
                print(attn_norm2_layer_names)
            freeze_attn_norm3 = unet_freeze_config.get("freeze_attention_norm3", None)
            if freeze_attn_norm3 is not None:
                print(
                    f"{'' if freeze_attn_norm3 else 'un'}freezing attention norm3 layers:"
                )
                print(attn_norm3_layer_names)

            freeze_attn_feedforward = unet_freeze_config.get(
                "freeze_attention_feedforward", None
            )
            if freeze_attn_feedforward is not None:
                print(
                    f"{'' if freeze_attn_feedforward else 'un'}freezing attention feedforward layers:"
                )
                print(attn_feedforward_layer_names)

            freeze_resnets_norm1 = unet_freeze_config.get("freeze_resnets_norm1", None)
            if freeze_resnets_norm1 is not None:
                print(
                    f"{'' if freeze_resnets_norm1 else 'un'}freezing resnets norm1 layers:"
                )
                print(resnets_norm1_layer_names)
            freeze_resnets_norm2 = unet_freeze_config.get("freeze_resnets_norm2", None)
            if freeze_resnets_norm2 is not None:
                print(
                    f"{'' if freeze_resnets_norm2 else 'un'}freezing resnets norm2 layers:"
                )
                print(resnets_norm2_layer_names)
            freeze_resnets_conv2 = unet_freeze_config.get("freeze_resnets_conv2", None)
            if freeze_resnets_conv2 is not None:
                print(
                    f"{'' if freeze_resnets_conv2 else 'un'}freezing resnets conv2 layers:"
                )
                print(resnets_conv2_layer_names)

            freeze_self_attn = unet_freeze_config.get("freeze_self_attention", None)
            self_attn_layer_names = list(
                self._get_self_attention_layer_names(
                    unet,
                    cross_attention_dim_to_ignore=cross_attention_dim_to_find,
                )
            )

            upearly_attn_layer_names = list(
                self._get_upearly_attention_layer_names(
                    unet,
                    cross_attention_dim=cross_attention_dim_to_find,
                    cross_attn=True,
                    self_attn=True,
                )
            )
            freeze_upearly_attn = unet_freeze_config.get(
                "freeze_upearly_attention", None
            )
            if freeze_upearly_attn is not None:
                print(
                    f"{'' if freeze_self_attn else 'un'}freezing self up-early attention layers:"
                )
                print(upearly_attn_layer_names)

            time_embedding_layer_names = [
                name
                for name, _ in unet.named_parameters()
                if name.startswith("time_embedding.linear")
            ]
            time_proj_layer_names = [
                name for name, _ in unet.named_parameters() if "time_emb_proj" in name
            ]

            freeze_spatial_resnets = unet_freeze_config.get(
                "freeze_spatial_resnets", None
            )
            spatial_resnet_prefixes = [
                "mid_block.resnets",
                "down_blocks.2.resnets",
                "down_blocks.3.resnets",
                "up_blocks.0.resnets",
                "up_blocks.1.resnets",
            ]
            freeze_all_resnets = unet_freeze_config.get("freeze_all_resnets", None)
            resnet_layer_prefixes = (
                [f"down_blocks.{i}.resnets" for i in range(4)]
                + ["mid_blocks.resnets"]
                + [f"up_blocks.{i}.resnets" for i in range(4)]
            )
            freeze_late_up_resnets = unet_freeze_config.get(
                "freeze_late_up_resnets", None
            )
            late_up_resnet_layer_prefixes = [
                "up_blocks.2.resnets",
                "up_blocks.3.resnets",
            ]
            freeze_early_up_resnets = unet_freeze_config.get(
                "freeze_early_up_resnets", None
            )
            early_up_resnet_layer_prefixes = [
                "up_blocks.0.resnets",
                "up_blocks.1.resnets",
                "up_blocks.2.resnets",
            ]
            freeze_time_embedding_and_proj = unet_freeze_config.get(
                "freeze_time_embedding_and_proj", None
            )
            freeze_time_embedding = unet_freeze_config.get(
                "freeze_time_embedding", freeze_time_embedding_and_proj
            )
            freeze_time_proj = unet_freeze_config.get(
                "freeze_time_proj", freeze_time_embedding_and_proj
            )

            def should_freeze_from_optimizer_json(n):
                # maybe freeze
                if freeze_cross_attn is not None and any(
                    n.startswith(prefix) for prefix in cross_attn_layer_names
                ):
                    return freeze_cross_attn
                elif freeze_self_attn is not None and any(
                    n.startswith(prefix) for prefix in self_attn_layer_names
                ):
                    return freeze_self_attn
                elif freeze_attn_feedforward is not None and any(
                    n.startswith(prefix) for prefix in attn_feedforward_layer_names
                ):
                    return freeze_attn_feedforward
                elif freeze_attn_norm2 is not None and any(
                    n.startswith(prefix) for prefix in attn_norm2_layer_names
                ):
                    return freeze_attn_norm2
                elif freeze_attn_norm3 is not None and any(
                    n.startswith(prefix) for prefix in attn_norm3_layer_names
                ):
                    return freeze_attn_norm3
                elif freeze_time_embedding is not None and any(
                    n.startswith(prefix) for prefix in time_embedding_layer_names
                ):
                    return freeze_time_embedding
                elif freeze_time_proj is not None and any(
                    n.startswith(prefix) for prefix in time_proj_layer_names
                ):
                    return freeze_time_proj
                elif freeze_resnets_norm1 is not None and any(
                    n.startswith(prefix) for prefix in resnets_norm1_layer_names
                ):
                    return freeze_resnets_norm1
                elif freeze_resnets_norm2 is not None and any(
                    n.startswith(prefix) for prefix in resnets_norm2_layer_names
                ):
                    return freeze_resnets_norm2
                elif freeze_resnets_conv2 is not None and any(
                    n.startswith(prefix) for prefix in resnets_conv2_layer_names
                ):
                    return freeze_resnets_conv2
                elif freeze_spatial_resnets is not None and any(
                    n.startswith(prefix) for prefix in spatial_resnet_prefixes
                ):
                    return freeze_spatial_resnets
                elif freeze_upearly_attn is not None and any(
                    n.startswith(prefix) for prefix in upearly_attn_layer_names
                ):
                    return freeze_upearly_attn

                elif freeze_late_up_resnets is not None and any(
                    n.startswith(prefix) for prefix in late_up_resnet_layer_prefixes
                ):
                    return freeze_late_up_resnets
                elif freeze_early_up_resnets is not None and any(
                    n.startswith(prefix) for prefix in early_up_resnet_layer_prefixes
                ):
                    return freeze_early_up_resnets
                elif freeze_all_resnets is not None and any(
                    n.startswith(prefix) for prefix in resnet_layer_prefixes
                ):
                    return freeze_all_resnets
                # fallback to general prefixes
                return any(n.startswith(prefix) for prefix in freeze_prefixes)

            should_freeze = lambda name: should_freeze_from_optimizer_json(name)

        for n, p in unet.named_parameters():
            # _ed_force_trainable: base-mechanism parameters the reference
            # always trains (e.g. the SANA y_buffer cond-dropout buffer set in
            # core/conditioning.seed_sana_y_buffer) — freeze regexes target
            # backbone weights, not these.
            p.requires_grad = not should_freeze(n) or getattr(p, "_ed_force_trainable", False)

        return list(
            itertools.chain(
                [np for np in unet.named_parameters() if np[1].requires_grad]
            )
        )

    def _apply_text_encoder_freeze(self, text_encoder) -> chain[torch.nn.Parameter]:
        num_layers = len(text_encoder.text_model.encoder.layers)
        unfreeze_embeddings = True
        unfreeze_last_n_layers = None
        unfreeze_final_layer_norm = True
        if "freeze_front_n_layers" in self.te_freeze_config:
            logging.warning(
                ' * Found "freeze_front_n_layers" in JSON, please use "unfreeze_last_n_layers" instead'
            )
            freeze_front_n_layers = self.te_freeze_config["freeze_front_n_layers"]
            if freeze_front_n_layers < 0:
                # eg -2 = freeze all but the last 2
                unfreeze_last_n_layers = -freeze_front_n_layers
            else:
                unfreeze_last_n_layers = num_layers - freeze_front_n_layers
        if "unfreeze_last_n_layers" in self.te_freeze_config:
            unfreeze_last_n_layers = self.te_freeze_config["unfreeze_last_n_layers"]

        if unfreeze_last_n_layers is None:
            # nothing specified: default behaviour
            unfreeze_last_n_layers = num_layers
        else:
            # something specified:
            # assert(unfreeze_last_n_layers > 0)
            if unfreeze_last_n_layers < num_layers:
                # if we're unfreezing layers then by default we ought to freeze the embeddings
                unfreeze_embeddings = False

        if "freeze_embeddings" in self.te_freeze_config:
            unfreeze_embeddings = not self.te_freeze_config["freeze_embeddings"]
        if "freeze_final_layer_norm" in self.te_freeze_config:
            unfreeze_final_layer_norm = not self.te_freeze_config[
                "freeze_final_layer_norm"
            ]

        parameters = itertools.chain([])

        if unfreeze_embeddings:
            parameters = itertools.chain(
                parameters, text_encoder.text_model.embeddings.named_parameters()
            )
        else:
            print(" ❄️ freezing embeddings")
            # for p in text_encoder.text_model.embeddings.parameters():
            #    p.requires_grad = False

        if unfreeze_last_n_layers >= num_layers:
            parameters = itertools.chain(
                parameters, text_encoder.text_model.encoder.layers.named_parameters()
            )
        else:
            # freeze the specified CLIP text encoder layers
            layers = text_encoder.text_model.encoder.layers
            first_layer_to_unfreeze = num_layers - unfreeze_last_n_layers
            print(
                f" ❄️ freezing text encoder layers 1-{first_layer_to_unfreeze} out of {num_layers} layers total"
            )
            parameters = itertools.chain(
                parameters, layers[first_layer_to_unfreeze:].named_parameters()
            )
            for l in layers[:first_layer_to_unfreeze]:
                for p in l.parameters():
                    p.requires_grad = False

        if unfreeze_final_layer_norm:
            parameters = itertools.chain(
                parameters, text_encoder.text_model.final_layer_norm.named_parameters()
            )
        else:
            print(" ❄️ freezing final layer norm")
            for p in text_encoder.text_model.final_layer_norm.parameters():
                p.requires_grad = False

        return parameters

    def setup_lora_training(
        self, args, model: "TrainingModel"
    ) -> tuple[list[tuple[str, torch.nn.Parameter]], list[tuple[str, torch.nn.Parameter]]]:
        """LoRA adapters are attached at model-load time; collect trainable (adapter) params."""
        text_encoder_params = []
        if not args.disable_textenc_training:
            text_encoder_params = list(
                filter(
                    lambda p: p[1].requires_grad, model.text_encoder.named_parameters()
                )
            )
            if model.text_encoder_2 is not None:
                text_encoder_params += list(
                    filter(
                        lambda p: p[1].requires_grad,
                        model.text_encoder_2.named_parameters(),
                    )
                )
        unet_params = []
        if not args.disable_unet_training:
            unet_params = list(
                filter(lambda p: p[1].requires_grad, model.unet.named_parameters())
            )
        return text_encoder_params, unet_params


def log_optimizer(
    label: str, optimizer: torch.optim.Optimizer, betas, epsilon, weight_decay, lr
):
    """
    logs the optimizer settings
    """
    all_params = sum([g["params"] for g in optimizer.param_groups], [])
    frozen_parameter_count = len([p for p in all_params if not p.requires_grad])
    total_parameter_count = len(all_params)
    frozen_float_count = sum(p.numel() for p in all_params if not p.requires_grad)
    total_float_count = sum(p.numel() for p in all_params)
    if frozen_parameter_count > 0:
        param_info = (
            f"({total_parameter_count}[{total_float_count}] parameters, {frozen_parameter_count} [{frozen_float_count}] frozen)"
        )
    else:
        param_info = f"({total_parameter_count} parameters, {total_float_count} floats)"

    logging.info(
        f"{Fore.CYAN} * {label} optimizer: {optimizer.__class__.__name__} {param_info} *{Style.RESET_ALL}"
    )
    logging.info(
        f"{Fore.CYAN}    lr: {lr}, betas: {betas}, epsilon: {epsilon}, weight_decay: {weight_decay} *{Style.RESET_ALL}"
    )


def _get_grad_norm(parameters) -> float:
    parameters = [p for p in parameters if p.grad is not None and p.requires_grad]
    if len(parameters) == 0:
        return 0.0
    else:
        device = parameters[0].grad.device
        return torch.norm(
            torch.stack([torch.norm(p.grad.detach()).to(device) for p in parameters]),
            2.0,
        ).item()


def _get_optimizer_norm(optimizer, name: str) -> float | None:
    with torch.no_grad():
        norms = []
        for group in optimizer.param_groups:
            for p in group["params"]:
                if p in optimizer.state:
                    state = optimizer.state[p]
                    if name in state:
                        s = state[name]
                        # Dequantize torchao quantized optimizer states before norm computation
                        if hasattr(s, 'dequantize'):
                            s = s.dequantize()
                        norms.append(torch.norm(s).item() ** 2)
        if len(norms) == 0:
            return None
        return sum(norms) ** 0.5


def _get_moment_norms(optimizer) -> tuple[float, float]:
    if optimizer is None:
        return 0, 0
    with torch.no_grad():
        exp_avg_norms = []
        exp_avg_sq_norms = []
        for group in optimizer.param_groups:
            for p in group["params"]:
                if p in optimizer.state:
                    state = optimizer.state[p]
                    if "exp_avg" in state and "exp_avg_sq" in state:
                        exp_avg_norms.append(torch.norm(state["exp_avg"]).item() ** 2)
                        exp_avg_sq_norms.append(
                            torch.norm(state["exp_avg_sq"]).item() ** 2
                        )

        return sum(exp_avg_norms) ** 0.5, sum(exp_avg_sq_norms) ** 0.5


def _get_findlr_scheduler(
    optimizer: Optimizer, min_lr: float, base_lr: float, num_warmup_steps: int
) -> LambdaLR:
    """
    Create a schedule with a learning rate that increases exponentially from min_lr to base_lr over num_warmup_steps.
    """

    def findlr_lambda(current_step: int):
        if current_step >= num_warmup_steps:
            # just use base_lr
            return 1.0

        t = current_step / num_warmup_steps
        # LambdaLR multiplies by base_lr, so we need to return the ratio of the desired LR to base_lr
        return (min_lr * (base_lr / min_lr) ** t) / base_lr

    return LambdaLR(optimizer, findlr_lambda)


debug_log_counter = 0

def _get_polynomial_decay_schedule_with_warmup_adj(
    optimizer: Optimizer,
    num_warmup_steps: int,
    num_training_steps: int,
    lr_init: float,
    num_cycles: int = 1,
    lr_end: float = 1e-7,
    power: float = 1.0,
    last_epoch: int = -1,
) -> LambdaLR:
    """
    Adapted from diffusers get_polynomial_decay_schedule_with_warmup to remove the restrictive check on strictly decreasing LR

    Create a schedule with a learning rate that decreases as a polynomial decay from the initial lr set in the
    optimizer to end lr defined by *lr_end*, after a warmup period during which it increases linearly from 0 to the
    initial lr set in the optimizer.

    Args:
        optimizer ([`~torch.optim.Optimizer`]):
            The optimizer for which to schedule the learning rate.
        num_warmup_steps (`int`):
            The number of steps for the warmup phase.
        num_training_steps (`int`):
            The total number of training steps.
        lr_end (`float`, *optional*, defaults to 1e-7):
            The end LR.
        power (`float`, *optional*, defaults to 1.0):
            Power factor.
        last_epoch (`int`, *optional*, defaults to -1):
            The index of the last epoch when resuming training.
        num_cycles (`int`, *optional*, defaults to 1):
            How many times to repeat the cycle of warmup/cooldown during training.

    Note: *power* defaults to 1.0 as in the fairseq implementation, which in turn is based on the original BERT
    implementation at
    https://github.com/google-research/bert/blob/f39e881b169b9d53bea03d2d341b31707a6c052b/optimization.py#L37

    Return:
        `torch.optim.lr_scheduler.LambdaLR` with the appropriate schedule.

    """

    num_warmup_steps_cycle = math.ceil(num_warmup_steps / num_cycles)
    num_training_steps_cycle = math.ceil(num_training_steps / num_cycles)

    def lr_lambda_cycleinternal(current_cycle_step: int):
        if current_cycle_step < num_warmup_steps_cycle:
            return float(current_cycle_step) / float(max(1, num_warmup_steps_cycle))
        elif current_cycle_step > num_training_steps_cycle:
            return lr_end / lr_init  # as LambdaLR multiplies by lr_init
        else:
            lr_range = lr_init - lr_end
            decay_steps = num_training_steps_cycle - num_warmup_steps_cycle
            pct_remaining = min(1, max(
                0,
                1 - (current_cycle_step - num_warmup_steps_cycle) / decay_steps
            ))
            global debug_log_counter
            debug_log_counter += 1
            decay = lr_range * pct_remaining**power + lr_end
            if (debug_log_counter % 5) == 0:
                logging.info(f" * polynomial decay: {lr_init=} {lr_end=} {lr_range=}; {decay_steps=} -> {pct_remaining=} -> {decay=} -> multiply factor={decay/lr_init}")
            return decay / lr_init  # as LambdaLR multiplies by lr_init

    def lr_lambda(current_step: int):
        current_cycle_step = current_step % int(
            num_warmup_steps_cycle + num_training_steps_cycle
        )
        return lr_lambda_cycleinternal(current_cycle_step)

    return LambdaLR(optimizer, lr_lambda, last_epoch)


def _should_freeze_from_regexes(regexes: str, name: str) -> bool:
    # regex can be multi-command - separated by ;
    # 1. split at ;
    # 2. apply each rule in sequence, last match wins
    should_freeze = False
    rules = regexes.split(";")
    for rule in rules:
        rule = rule.strip()
        if rule == "":
            continue
        if rule.startswith("#"):
            # comment
            continue
        if rule.startswith("freeze "):
            is_negative = False
            pattern = rule.replace("freeze ", "", 1).strip()
        elif rule.startswith("unfreeze "):
            is_negative = True
            pattern = rule.replace("unfreeze ", "", 1).strip()
        else:
            logging.warning(
                f"* Parsing old-style unet_freeze_regex rule '{rule}' with ! for unfreeze - please use 'freeze'/'unfreeze' keywords instead"
            )
            if rule.startswith("!"):
                is_negative = True
                pattern = rule[1:].strip()
            else:
                is_negative = False
                pattern = rule
        if re.search(pattern, name):
            should_freeze = not is_negative
    return should_freeze


def _log_grad_norms(optimizer, writer_or_tracker, optimizer_name, global_step):
    track = global_step is None
    for name in "exp_avg", "exp_avg_sq", "s":
        norm = _get_optimizer_norm(optimizer, name)
        if norm is not None:
            tag = f"optimizer/{optimizer_name}_{name}"
            if track:
                writer_or_tracker(tag, norm)
            else:
                writer_or_tracker.add_scalar(tag, norm, global_step)

    if type(optimizer) is Prodigy:
        for group_idx, group in enumerate(optimizer.param_groups):
            tags = {
                f"optimizer/{optimizer_name}_prodigy_d_group_{group_idx}": group["d"],
                f"optimizer/{optimizer_name}_prodigy_d_hat_group_{group_idx}": group.get("d_hat", group["d"]),
            }
            if "d_numerator" in group and "d_denom" in group:
                tags[f"optimizer/{optimizer_name}_prodigy_d_numerator_group_{group_idx}"] = group["d_numerator"]
                tags[f"optimizer/{optimizer_name}_prodigy_d_denom_group_{group_idx}"] = group["d_denom"]
                if group["d_denom"] > 0:
                    tags[f"optimizer/{optimizer_name}_prodigy_d_raw_ratio_group_{group_idx}"] = group["d_numerator"] / group["d_denom"]
            for tag, value in tags.items():
                if track:
                    writer_or_tracker(tag, value)
                else:
                    writer_or_tracker.add_scalar(tag, value, global_step)
