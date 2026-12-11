import logging
import os
from typing import Callable, Optional, Union, Dict, Any, Tuple

import line_profiler
from typing_extensions import Self

import torch
from diffusers import SchedulerMixin, ConfigMixin, FlowMatchEulerDiscreteScheduler
from diffusers.configuration_utils import register_to_config, FrozenDict


class TrainFlowMatchEulerDiscreteScheduler(FlowMatchEulerDiscreteScheduler):

    #@classmethod
    #def from_pretrained(
    #    cls,
    #    pretrained_model_name_or_path: Optional[Union[str, os.PathLike]] = None,
    #    subfolder: Optional[str] = None,
    #    return_unused_kwargs=False,
    #    **kwargs,
    #) -> Self:
    #    scheduler_ref = FlowMatchEulerDiscreteScheduler.from_pretrained(#pretrained_model_name_or_path=pretrained_model_name_or_path,
    #                                                                subfolder=subfolder,
    #                                                                return_unused_kwargs=False,
    #                                                                **kwargs)
    #    print("TrainFlowMatchEulerDiscreteScheduler.from_pretrained: shift=", scheduler_ref.shift)
    #    (scheduler, unused_kwargs) = cls.from_config(scheduler_ref.config,
    #                                                 return_unused_kwargs=True,
    #                                                 **kwargs)
    #    scheduler.config.prediction_type = 'flow_prediction'
    #    if return_unused_kwargs:
    #        return (scheduler, unused_kwargs)
    #    else:
    #        return scheduler

    #@classmethod
    #def from_config(
    #    cls, config: Union[FrozenDict, Dict[str, Any]] = None, return_unused_kwargs=False, **kwargs
    #) -> Union[Self, Tuple[Self, Dict[str, Any]]]:
    #    model, unused_kwargs = ConfigMixin.from_config.__func__(cls, config, return_unused_kwargs=True, **kwargs)
    #    model.config.prediction_type = 'flow_prediction'
    #    print(f'from_config shift saved: {super().shift}, dynamic: {model.config.use_dynamic_shifting}, #type: {model.config.time_shift_type}')
    #    if return_unused_kwargs:
    #        return model, unused_kwargs
    #    else:
    #        return model


    #def __init__(self, **kwargs):
    #    super().__init__(**kwargs)
    #    print(f'__init__ shift saved: {super().shift}, dynamic: {self.config.use_dynamic_shifting}, type: {self.config.time_shift_type}')
    #   self.config.prediction_type = "flow_prediction"


    @staticmethod
    def get_shifted_timesteps(timestep_indices, timestep_values):
        """ For incoming timestep indices (from 0 to num_train_timesteps-1), get the exact timesteps incorporating any shift """
        # this assertion is slow
        #assert timestep_indices.min() >= 0 and timestep_indices.max() < len(timestep_values), \
        #    f"Timestep indices should be >=0, <{len(timestep_values)} but got min {timestep_indices.min()} max {timestep_indices.max()}"

        # timestep indices goes from 0 to 999 but self.timesteps goes from 1000 to 1
        # so we need to reverse the indices
        indices_reversed = len(timestep_values) - 1 - timestep_indices.cpu()
        return timestep_values[indices_reversed].to(timestep_indices.device)

    def get_sigmas_for_timesteps(self, timesteps: torch.Tensor):
        """ For the given timesteps, get the corresponding sigmas """
        indices = (timesteps[:, None] == self.timesteps[None, :]).nonzero(as_tuple=True)[1]
        return self.sigmas[indices]


    def get_best_timestep_for_sigma(self, sigma: float):
        delta = (self.sigmas - sigma).abs()
        index = torch.argmin(delta).item()
        return self.timesteps[min(index, self.timesteps.shape[0]-1)]


    def set_training_shift(self, shift: float):
        """Rebuild the training timestep/sigma grid with a fixed non-dynamic shift.

        Reproduces FlowMatchEulerDiscreteScheduler.__init__'s grid math exactly
        (linear timesteps 1000->1, sigma = t/N, sigma' = shift*sigma /
        (1 + (shift-1)*sigma)) but with `shift` applied unconditionally.
        set_timesteps() cannot substitute: it re-derives its linspace from
        sigma_min/sigma_max, which __init__ already stored post-shift.

        Used by --sana_flow_shift (opt-in comparison harness; see
        doc/SANA_VIDEO_DEBUG.md §3 and debug/sana_ref/timestep_shift_and_loss.py).
        """
        num_train = self.config.num_train_timesteps
        t = torch.linspace(1, num_train, num_train, dtype=torch.float32).flip(0)
        sigma = t / num_train
        sigmas = shift * sigma / (1 + (shift - 1) * sigma)
        self.set_shift(shift)
        self.timesteps = sigmas * num_train
        self.sigmas = sigmas.to("cpu")  # match __init__: avoid GPU/CPU sync per draw
        self.sigma_min = self.sigmas[-1].item()
        self.sigma_max = self.sigmas[0].item()

    @property
    def shift(self):
        return super().shift

    def add_noise(self, latents: torch.Tensor, noise: torch.Tensor, timesteps: torch.Tensor) -> torch.Tensor:
        return self.scale_noise(latents, timesteps, noise)




class SDPipelineInferenceFlowMatchEulerDiscreteScheduler(FlowMatchEulerDiscreteScheduler):

    @property
    def init_noise_sigma(self):
        return 1

    def scale_model_input(self, x, t):
        return x

    def add_noise(self, latents, noise, timesteps):
        return self.scale_noise(latents, timesteps, noise)

    def set_timesteps(
        self,
        num_inference_steps: Optional[int]=None,
        device: Union[str, torch.device] = None,
        sigmas: Optional[list[float]] = None,
        mu: Optional[float] = None,
        timesteps: Optional[list[float]] = None,
        **kwargs
    ):
        """Named parameters, not a bare ``**kwargs``, because diffusers'
        ``retrieve_timesteps()`` introspects this signature to decide whether the
        scheduler supports a custom ``sigmas`` schedule. A catch-all reads as
        "unsupported", so every pipeline that computes its own sigmas — Z-Image
        among them — died before the first denoising step (bd 1qe). ``**kwargs``
        stays for scheduler variants that take extra arguments (Flux's ``seq_len``).
        """
        if self.config.use_dynamic_shifting and mu is None:
            mu = self.shift
        super().set_timesteps(num_inference_steps=num_inference_steps, device=device,
                              sigmas=sigmas, mu=mu, timesteps=timesteps, **kwargs)
        #print(f'timesteps ({num_inference_steps}):', self.timesteps)
