# =============================================================================
# VENDORED REFERENCE — NVlabs/Sana official video training (Apache-2.0)
# -----------------------------------------------------------------------------
# Purpose: hand-vendored ground-truth for the 1:1 comparison harness
# (bead EveryDream2trainer-2up / 2up.1; see doc/SANA_VIDEO_DEBUG.md).
# Reference material ONLY — NOT importable production code of this repo:
# excerpts preserve upstream indentation and reference names that do not
# exist here. Do not edit to "make it run"; do not import from training code.
#
# Upstream repo:    https://github.com/NVlabs/Sana
# Pinned commit:    890e5000edb08ffbdaab3e5b0d6fbe25a8b2b3b7 (branch main, 2026-10-29)
# Model targeted:   Efficient-Large-Model/SANA-Video_2B_480p_diffusers
#                   (configs/sana_video_config/Sana_2000M_480px_AdamW_fsdp.yaml,
#                   task t2v, NOT Sana Video 2.0, NOT the 1600M chunk variant)
# Upstream license: Apache-2.0 — repo-root LICENSE verified at pinned commit;
#                   every upstream source file carries SPDX header
#                   "SPDX-License-Identifier: Apache-2.0".
# Extracted:        2026-11-01
# =============================================================================

# Comparison area 2+5: timestep/sigma sampling, the flow_shift reparameterization,
# noise interpolation (q_sample), and the loss target/weighting.
# KEY FACTS (verified 2026-11-01, all against commit $SHA):
#   * "shift" is the SAME mathematical object in every implementation:
#     sigma' = s*sigma / (1 + (s-1)*sigma) — the standard flow-matching time
#     reparameterization. Fixed points 0->0, 1->1; s>1 moves mass to high noise.
#   * Official TRAINING shift for SANA-Video_2B_480p is flow_shift: 3.0
#     (yaml below); inference_flow_shift: 7.0 is for the in-script DPMS sampler.
#     The 8.0 seen in the HF diffusers scheduler_config.json belongs to
#     DPMSolverMultistepScheduler (end-user inference) — NOT training.
#   * The shift is applied ONCE to the sigma grid at SpacedDiffusion construction;
#     both q_sample (noising) and the model's timestep input (timestep_map) then
#     read the SHIFTED grid. Timesteps handed to the model are sigma'*1000
#     (float, truncated to .long() by the model forward when
#     timestep_norm_scale_factor == 1.0, the default).
#   * Target convention: FLOW_VELOCITY -> target = noise - x_start  (v = eps - z0).
#   * Loss weighting: NONE by default. snr=False (config.train.snr_loss default),
#     timestep_weight=False, no min-SNR. Plain mean_flat((target-output)**2).
#     The logit-normal DENSITY over timesteps is itself the "weighting"
#     (SD3-style), sampled BEFORE the shift lookup.

# ---------------------------------------------------------------------------
# [upstream diffusion/scheduler/iddpm.py lines 26-80] — Scheduler() factory -> SpacedDiffusion for flow prediction
# ---------------------------------------------------------------------------
def Scheduler(
    timestep_respacing,
    noise_schedule="linear",
    use_kl=False,
    sigma_small=False,
    predict_xstart=False,
    predict_flow_v=False,
    learn_sigma=True,
    pred_sigma=True,
    rescale_learned_sigmas=False,
    diffusion_steps=1000,
    snr=False,
    return_startx=False,
    flow_shift=1.0,
):
    betas = gd.get_named_beta_schedule(noise_schedule, diffusion_steps)
    if use_kl:
        loss_type = gd.LossType.RESCALED_KL
    elif rescale_learned_sigmas:
        loss_type = gd.LossType.RESCALED_MSE
    else:
        loss_type = gd.LossType.MSE
    if timestep_respacing is None or timestep_respacing == "":
        timestep_respacing = [diffusion_steps]
    if predict_xstart:
        model_mean_type = gd.ModelMeanType.START_X
    elif predict_flow_v:
        model_mean_type = gd.ModelMeanType.FLOW_VELOCITY
    else:
        model_mean_type = gd.ModelMeanType.EPSILON
    return SpacedDiffusion(
        use_timesteps=space_timesteps(diffusion_steps, timestep_respacing),
        betas=betas,
        model_mean_type=model_mean_type,
        model_var_type=(
            (
                (gd.ModelVarType.FIXED_LARGE if not sigma_small else gd.ModelVarType.FIXED_SMALL)
                if not learn_sigma
                else gd.ModelVarType.LEARNED_RANGE
            )
            if pred_sigma
            else None
        ),
        loss_type=loss_type,
        snr=snr,
        return_startx=return_startx,
        # rescale_timesteps=rescale_timesteps,
        flow="flow" in noise_schedule,
        flow_shift=flow_shift,
        diffusion_steps=diffusion_steps,
    )

# ---------------------------------------------------------------------------
# [upstream diffusion/model/respace.py lines 112-154] — compute_density_for_timestep_sampling (SD3-style; logit_normal)
# ---------------------------------------------------------------------------
def compute_density_for_timestep_sampling(
    weighting_scheme: str,
    batch_size: int,
    logit_mean: float = None,
    logit_std: float = None,
    mode_scale: float = None,
    p_low: float = None,
    p_high: float = None,
):
    """Compute the density for sampling the timesteps when doing SD3 training.

    Courtesy: This was contributed by Rafie Walker in https://github.com/huggingface/diffusers/pull/8528.

    SD3 paper reference: https://arxiv.org/abs/2403.03206v1.
    """
    if weighting_scheme == "logit_normal":
        # See 3.1 in the SD3 paper ($rf/lognorm(0.00,1.00)$).
        u = th.normal(mean=logit_mean, std=logit_std, size=(batch_size,), device="cpu")
        u = th.nn.functional.sigmoid(u)
    elif weighting_scheme == "stretched_logit_normal":
        assert p_low is not None and p_high is not None, "p_low and p_high must be provided for stretched_logit_normal"
        # See 3.1 in the SD3 paper ($rf/lognorm(0.00,1.00)$).
        u = stretched_logit_normal(
            n=batch_size,
            mu=logit_mean,
            sigma=logit_std,
            p_low=p_low if p_low is not None else 0.0,
            p_high=p_high if p_high is not None else 1.0,
            device="cpu",
            dtype=th.float32,
        )
    elif weighting_scheme == "mode":
        u = th.rand(size=(batch_size,), device="cpu")
        u = 1 - u - mode_scale * (th.cos(math.pi * u / 2) ** 2 - 1 + u)
    elif weighting_scheme == "logit_normal_trigflow":
        sigma = th.randn(batch_size, device="cpu")
        sigma = (sigma * logit_std + logit_mean).exp()
        u = th.atan(sigma / 0.5)
    else:
        u = th.rand(size=(batch_size,), device="cpu")
    return u



# ---------------------------------------------------------------------------
# [upstream diffusion/model/respace.py lines 533-608] — SpacedDiffusion.__init__ (THE SHIFT) + _WrappedModel timestep mapping
# ---------------------------------------------------------------------------
class SpacedDiffusion(GaussianDiffusion):
    """
    A diffusion process which can skip steps in a base diffusion process.
    :param use_timesteps: a collection (sequence or set) of timesteps from the
                          original diffusion process to retain.
    :param kwargs: the kwargs to create the base diffusion process.
    """

    def __init__(self, use_timesteps, **kwargs):
        self.use_timesteps = set(use_timesteps)
        self.timestep_map = []
        self.original_num_steps = len(kwargs["betas"])

        flow_shift = kwargs.pop("flow_shift")
        diffusion_steps = kwargs.pop("diffusion_steps")
        base_diffusion = GaussianDiffusion(**kwargs)  # pylint: disable=missing-kwoa
        last_alpha_cumprod = 1.0
        if kwargs.get("model_mean_type", False) == gd.ModelMeanType.FLOW_VELOCITY:
            new_sigmas = flow_shift * base_diffusion.sigmas / (1 + (flow_shift - 1) * base_diffusion.sigmas)
            self.timestep_map = new_sigmas * diffusion_steps
            # self.timestep_map = list(self.use_timesteps)
            kwargs["sigmas"] = np.array(new_sigmas)
            super().__init__(**kwargs)
        else:
            new_betas = []
            for i, alpha_cumprod in enumerate(base_diffusion.alphas_cumprod):
                if i in self.use_timesteps:
                    new_betas.append(1 - alpha_cumprod / last_alpha_cumprod)
                    last_alpha_cumprod = alpha_cumprod
                    self.timestep_map.append(i)
            kwargs["betas"] = np.array(new_betas)
            super().__init__(**kwargs)

    def p_mean_variance(self, model, *args, **kwargs):  # pylint: disable=signature-differs
        return super().p_mean_variance(self._wrap_model(model), *args, **kwargs)

    def training_losses(self, model, *args, **kwargs):  # pylint: disable=signature-differs
        return super().training_losses(self._wrap_model(model), *args, **kwargs)

    def training_losses_diffusers(self, model, *args, **kwargs):  # pylint: disable=signature-differs
        return super().training_losses_diffusers(self._wrap_model(model), *args, **kwargs)

    def condition_mean(self, cond_fn, *args, **kwargs):
        return super().condition_mean(self._wrap_model(cond_fn), *args, **kwargs)

    def condition_score(self, cond_fn, *args, **kwargs):
        return super().condition_score(self._wrap_model(cond_fn), *args, **kwargs)

    def _wrap_model(self, model):
        if isinstance(model, _WrappedModel):
            return model
        return _WrappedModel(model, self.timestep_map, self.original_num_steps)

    def _scale_timesteps(self, t):
        # Scaling is done by the wrapped model.
        return t


class _WrappedModel:
    def __init__(self, model, timestep_map, original_num_steps):
        self.model = model
        self.timestep_map = timestep_map
        # self.rescale_timesteps = rescale_timesteps
        self.original_num_steps = original_num_steps

    def __call__(self, x, timestep, **kwargs):
        if self.timestep_map is None:
            return self.model(x, timestep=timestep, **kwargs)
        if callable(self.timestep_map):
            new_ts = self.timestep_map(timestep)
        else:
            map_tensor = th.tensor(self.timestep_map, device=timestep.device, dtype=timestep.dtype)
            new_ts = map_tensor[timestep]
        # if self.rescale_timesteps:
        #     new_ts = new_ts.float() * (1000.0 / self.original_num_steps)
        return self.model(x, timestep=new_ts, **kwargs)

# ---------------------------------------------------------------------------
# [upstream diffusion/model/gaussian_diffusion.py lines 142-148] — linear_flow beta schedule
# ---------------------------------------------------------------------------
    elif schedule_name == "linear_flow":
        scale = 1000 / num_diffusion_timesteps
        return get_beta_schedule(
            "linear",
            beta_start=scale * 1.0,
            beta_end=scale * 0.001,
            num_diffusion_timesteps=num_diffusion_timesteps,

# ---------------------------------------------------------------------------
# [upstream diffusion/model/gaussian_diffusion.py lines 230-245] — flow sigmas init: sigmas = 1 - betas; alphas = 1 - sigmas
# ---------------------------------------------------------------------------
        self.posterior_log_variance_clipped = (
            np.log(np.append(self.posterior_variance[1], self.posterior_variance[1:]))
            if len(self.posterior_variance) > 1
            else np.array([])
        )

        self.posterior_mean_coef1 = betas * np.sqrt(self.alphas_cumprod_prev) / (1.0 - self.alphas_cumprod)
        self.posterior_mean_coef2 = (1.0 - self.alphas_cumprod_prev) * np.sqrt(alphas) / (1.0 - self.alphas_cumprod)

        if self.flow:
            self.sigmas = 1.0 - betas if sigmas is None else sigmas
            self.alphas = 1.0 - self.sigmas

    def q_mean_variance(self, x_start, t):
        """
        Get the distribution q(x_t | x_0).

# ---------------------------------------------------------------------------
# [upstream diffusion/model/gaussian_diffusion.py lines 255-276] — q_sample: x_t = alphas[t]*x0 + sigmas[t]*noise
# ---------------------------------------------------------------------------
    def q_sample(self, x_start, t, noise=None):
        """
        Diffuse the data for a given number of diffusion steps.
        In other words, sample from q(x_t | x_0).
        :param x_start: the initial data batch.
        :param t: the number of diffusion steps (minus 1). Here, 0 means one step.
        :param noise: if specified, the split-out normal noise.
        :return: A noisy version of x_start.
        """
        if noise is None:
            noise = th.randn_like(x_start)
        assert noise.shape == x_start.shape
        if self.flow:
            return (
                _extract_into_tensor(self.alphas, t, x_start.shape) * x_start
                + _extract_into_tensor(self.sigmas, t, x_start.shape) * noise
            )
        else:
            return (
                _extract_into_tensor(self.sqrt_alphas_cumprod, t, x_start.shape) * x_start
                + _extract_into_tensor(self.sqrt_one_minus_alphas_cumprod, t, x_start.shape) * noise
            )

# ---------------------------------------------------------------------------
# [upstream diffusion/model/gaussian_diffusion.py lines 745-882] — training_losses: model call, FLOW_VELOCITY target, unweighted MSE
# ---------------------------------------------------------------------------
    def training_losses(
        self,
        model,
        x_start,
        timestep,
        model_kwargs=None,
        noise=None,
        skip_noise=False,
        timestep_weight=False,
        loss_mask=None,
    ):
        """
        Compute training losses for a single timestep.
        :param model: the model to evaluate loss on.
        :param x_start: the [N x C x ...] tensor of inputs.
        :param t: a batch of timestep indices.
        :param model_kwargs: if not None, a dict of extra keyword arguments to
            pass to the model. This can be used for conditioning.
        :param noise: if specified, the specific Gaussian noise to try to remove.
        :return: a dict with the key "loss" containing a tensor of shape [N].
                 Some mean or variance settings may also have other keys.
        """
        t = timestep
        if model_kwargs is None:
            model_kwargs = {}
        if skip_noise:
            x_t = x_start
        else:
            if noise is None:
                noise = th.randn_like(x_start)
            x_t = self.q_sample(x_start, t, noise=noise)

        terms = {}
        terms["noise"] = noise
        terms["x_t"] = x_t

        if self.loss_type == LossType.KL or self.loss_type == LossType.RESCALED_KL:
            terms["loss"] = self._vb_terms_bpd(
                model=model,
                x_start=x_start,
                x_t=x_t,
                t=t,
                clip_denoised=False,
                model_kwargs=model_kwargs,
            )["output"]
            if self.loss_type == LossType.RESCALED_KL:
                terms["loss"] *= self.num_timesteps
        elif self.loss_type == LossType.MSE or self.loss_type == LossType.RESCALED_MSE:
            # NOTE: SANA
            model_output = model(x_t, t, **model_kwargs)
            if isinstance(model_output, dict) and model_output.get("x", None) is not None:
                output = model_output["x"]
            else:
                output = model_output
            if self.return_startx and self.model_mean_type == ModelMeanType.EPSILON:
                B, C = x_t.shape[:2]
                assert output.shape == (B, C * 2, *x_t.shape[2:])
                output = th.split(output, C, dim=1)[0]
                return output, self._predict_xstart_from_eps(x_t=x_t, t=t, eps=output), x_t

            if self.model_var_type in [
                ModelVarType.LEARNED,
                ModelVarType.LEARNED_RANGE,
            ]:
                B, C = x_t.shape[:2]
                assert output.shape == (B, C * 2, *x_t.shape[2:])
                output, model_var_values = th.split(output, C, dim=1)
                # Learn the variance using the variational bound, but don't let it affect our mean prediction.
                frozen_out = th.cat([output.detach(), model_var_values], dim=1)
                terms["vb"] = self._vb_terms_bpd(
                    model=lambda *args, r=frozen_out, **kwargs: r,
                    x_start=x_start,
                    x_t=x_t,
                    t=t,
                    clip_denoised=False,
                )["output"]
                if self.loss_type == LossType.RESCALED_MSE:
                    # Divide by 1000 for equivalence with initial implementation.
                    # Without a factor of 1/1000, the VB term hurts the MSE term.
                    terms["vb"] *= self.num_timesteps / 1000.0

            target = {
                ModelMeanType.PREVIOUS_X: self.q_posterior_mean_variance(x_start=x_start, x_t=x_t, t=t)[0],
                ModelMeanType.START_X: x_start,
                ModelMeanType.EPSILON: noise,
                ModelMeanType.FLOW_VELOCITY: noise - x_start,
            }[self.model_mean_type]
            assert output.shape == target.shape == x_start.shape
            if self.snr:
                # NOTE: SANA NOT USE
                if self.model_mean_type == ModelMeanType.START_X:
                    pred_noise = self._predict_eps_from_xstart(x_t=x_t, t=t, pred_xstart=output)
                    pred_startx = output
                elif self.model_mean_type == ModelMeanType.EPSILON:
                    pred_noise = output
                    pred_startx = self._predict_xstart_from_eps(x_t=x_t, t=t, eps=output)
                # terms["mse_eps"] = mean_flat((noise - pred_noise) ** 2)
                # terms["mse_x0"] = mean_flat((x_start - pred_startx) ** 2)

                t = t[:, None, None, None].expand(pred_startx.shape)  # [128, 4, 32, 32]
                # best
                target = th.where(t > 249, noise, x_start)
                output = th.where(t > 249, pred_noise, pred_startx)

            # return model output for distillation
            terms["output"] = output
            loss = (target - output) ** 2
            if timestep_weight:
                weight = self.training_weight(timestep, loss.shape)
                loss = loss * weight

            if loss_mask is not None:
                # expand loss_mask to the same shape as loss
                loss_mask = loss_mask.expand(loss.shape)
                loss = loss * loss_mask
                loss = sum_flat(loss) / (sum_flat(loss_mask) + 1e-6)
                loss = loss[..., None]  # add a dim to make it compatible with other losses

            if model_kwargs.get("mask_ratio", False) and model_kwargs["mask_ratio"] > 0:
                assert "mask" in model_output
                loss = F.avg_pool2d(loss.mean(dim=1), model.model.module.patch_size).flatten(1)
                mask = model_output["mask"]
                unmask = 1 - mask
                terms["mse"] = mean_flat(loss * unmask) * unmask.shape[1] / unmask.sum(1)
                if model_kwargs["mask_loss_coef"] > 0:
                    terms["mae"] = model_kwargs["mask_loss_coef"] * mean_flat(loss * mask) * mask.shape[1] / mask.sum(1)
            else:
                terms["mse"] = mean_flat(loss)
            if "vb" in terms:
                terms["loss"] = terms["mse"] + terms["vb"]
            else:
                terms["loss"] = terms["mse"]
            if "mae" in terms:
                terms["loss"] = terms["loss"] + terms["mae"]
        else:
            raise NotImplementedError(self.loss_type)

        return terms

# ---------------------------------------------------------------------------
# [upstream diffusion/model/dpm_solver.py lines 850-854] — DPMS time_uniform_flow (INFERENCE path — same shift formula)
# ---------------------------------------------------------------------------
        elif skip_type == "time_uniform_flow":
            betas = torch.linspace(t_T, t_0, N + 1).to(device)
            sigmas = 1.0 - betas
            sigmas = (shift * sigmas / (1 + (shift - 1) * sigmas)).flip(dims=[0])
            return sigmas

# ---------------------------------------------------------------------------
# [upstream diffusion/scheduler/flow_euler_sampler.py lines 29-36] — FlowEuler sampler — Sana itself maps flow_shift -> diffusers shift kwarg
# ---------------------------------------------------------------------------
class FlowEuler:
    def __init__(self, model_fn, condition, uncondition, cfg_scale, flow_shift=3.0, model_kwargs=None, apg=None):
        self.model = model_fn
        self.condition = condition
        self.uncondition = uncondition
        self.cfg_scale = cfg_scale
        self.model_kwargs = model_kwargs
        self.scheduler = FlowMatchEulerDiscreteScheduler(shift=flow_shift)

