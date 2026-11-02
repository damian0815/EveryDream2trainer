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

# Comparison area 1: the video train step and how the transformer is invoked.
# Main upstream sources: train_video_scripts/train_video_ivjoint.py (the
# per-step train() body) and diffusion/model/gaussian_diffusion.py
# (training_losses -> model(x_t, t, y=..., mask=..., data_info=...)).
# Excerpts from train_video_ivjoint.py run inside train()'s per-step loop
# (indented 8-12 spaces); the VAE encode and text encode excerpts call into
# vae_wan_encode.py and text_encoder_gemma.py logic respectively.

# ---------------------------------------------------------------------------
# [upstream train_video_scripts/train_video_ivjoint.py lines 348-388] — per-step batch + Wan VAE encode (B,F,C,H,W -> B,C,F,H,W)
# ---------------------------------------------------------------------------
            # image, json_info, key = batch
            accelerator.wait_for_everyone()
            data_time_all += time.time() - data_time_start
            vae_time_start = time.time()
            data_info = batch[3]

            with torch.no_grad():
                if is_video_data:
                    if load_vae_feat:
                        z = batch[0].to(accelerator.device)
                    # Video data processing (original code)
                    else:
                        try:
                            z = vae_encode(
                                config.vae.vae_type,
                                vae,
                                batch[0].permute(0, 2, 1, 3, 4).to(vae_dtype),
                                device=accelerator.device,
                                cache_key=data_info["cache_key"],
                                if_cache=config.vae.if_cache,
                                data_info=data_info,
                            )  # B,F,C,H,W -> B,C,F,H,W
                        except Exception as e:
                            print(f"Error in vae_encode: {e}")
                            print(f"Data info: {data_info}")

                else:
                    # Image data processing (similar to stage1)
                    if batch[0].dim() == 4:
                        batch[0] = batch[0][:, :, None]  # B,C,H,W -> B,C,1,H,W
                    z = vae_encode(
                        config.vae.vae_type,
                        vae,
                        batch[0].to(vae_dtype),
                        device=accelerator.device,
                    )

            accelerator.wait_for_everyone()
            vae_time_all += time.time() - vae_time_start

            clean_images = z

# ---------------------------------------------------------------------------
# [upstream train_video_scripts/train_video_ivjoint.py lines 390-394] — text feature shortcut head
# ---------------------------------------------------------------------------
            lm_time_start = time.time()
            if load_text_feat:
                y = batch[1]  # bs, 1, N, C
                y_mask = batch[2]  # bs, 1, 1, N
            else:

# [elide upstream lines 395-401: T5 tokenization branch — not used with gemma-2-2b-it]

# ---------------------------------------------------------------------------
# [upstream train_video_scripts/train_video_ivjoint.py lines 402-434] — gemma text encode incl. CHI prepend + select_index
# ---------------------------------------------------------------------------
                elif "gemma" in config.text_encoder.text_encoder_name:
                    with torch.no_grad():
                        if not config.text_encoder.chi_prompt:
                            max_length_all = config.text_encoder.model_max_length
                            prompt = batch[1]
                        else:
                            chi_prompt = "\n".join(config.text_encoder.chi_prompt)
                            prompt = [chi_prompt + i for i in batch[1]]
                            num_sys_prompt_tokens = len(tokenizer.encode(chi_prompt))
                            max_length_all = (
                                num_sys_prompt_tokens + config.text_encoder.model_max_length - 2
                            )  # magic number 2: [bos], [_]
                        txt_tokens = tokenizer(
                            prompt,
                            padding="max_length",
                            max_length=max_length_all,
                            truncation=True,
                            return_tensors="pt",
                        ).to(accelerator.device)
                        select_index = [0] + list(
                            range(-config.text_encoder.model_max_length + 1, 0)
                        )  # first bos and end N-1
                        y = text_encoder(txt_tokens.input_ids, attention_mask=txt_tokens.attention_mask)[0][:, None][
                            :, :, select_index
                        ]
                        y_mask = txt_tokens.attention_mask[:, None, None][:, :, :, select_index]
                elif "Qwen" in config.text_encoder.text_encoder_name:
                    with torch.no_grad():
                        y, y_mask = text_encoder.get_prompt_embeds(prompt)
                        y_mask = y_mask[:, None, None]
                else:
                    print("error")
                    exit()

# ---------------------------------------------------------------------------
# [upstream train_video_scripts/train_video_ivjoint.py lines 436-450] — timestep sampling: uniform randint OR logit-normal density
# ---------------------------------------------------------------------------
            # Sample a random timestep for each image
            bs = clean_images.shape[0]
            timesteps = torch.randint(
                0, config.scheduler.train_sampling_steps, (bs,), device=clean_images.device
            ).long()
            if config.scheduler.weighting_scheme in ["logit_normal", "mode"]:
                # adapting from diffusers.training_utils
                u = compute_density_for_timestep_sampling(
                    weighting_scheme=config.scheduler.weighting_scheme,
                    batch_size=bs,
                    logit_mean=config.scheduler.logit_mean,
                    logit_std=config.scheduler.logit_std,
                    mode_scale=config.scheduler.mode_scale,
                )
                timesteps = (u * config.scheduler.train_sampling_steps).long().to(clean_images.device)

# ---------------------------------------------------------------------------
# [upstream train_video_scripts/train_video_ivjoint.py lines 451-496] — forward + loss + backward + grad clip + optimizer step
# ---------------------------------------------------------------------------
            grad_norm = None
            accelerator.wait_for_everyone()
            lm_time_all += time.time() - lm_time_start
            model_time_start = time.time()
            with accelerator.accumulate(model):
                # Predict the noise residual
                optimizer.zero_grad()
                loss_term = train_diffusion.training_losses(
                    model, clean_images, timesteps, model_kwargs=dict(y=y, mask=y_mask, data_info=data_info)
                )
                loss = loss_term["loss"].mean()

                # Temporal coherence loss (frame-difference consistency)
                if (
                    is_video_data
                    and hasattr(config.train, "temporal_coherence_loss")
                    and config.train.temporal_coherence_loss
                    and getattr(config.train, "temporal_coherence_weight", 0.0) > 0.0
                ):
                    try:
                        model_output = loss_term["output"]
                        # noise = loss_term["noise"]
                        x_t = loss_term["x_t"]

                        pred_x0 = x_t - timesteps.view(-1, 1, 1, 1, 1) / 1000.0 * model_output

                        if pred_x0.dim() == 5:
                            pred_diff = pred_x0[:, :, 1:] - pred_x0[:, :, :-1]
                            gt_diff = clean_images[:, :, 1:] - clean_images[:, :, :-1]
                            tc_loss = (pred_diff - gt_diff).pow(2).mean() * config.train.temporal_coherence_weight
                            loss = loss + tc_loss
                            loss_term["tc"] = tc_loss.detach()
                    except Exception:
                        pass

                accelerator.backward(loss)

                if accelerator.sync_gradients:
                    grad_norm = accelerator.clip_grad_norm_(model.parameters(), config.train.gradient_clip)
                    if not config.train.use_fsdp and config.train.ema_update and model_ema is not None:
                        ema_update(model_ema, model, config.train.ema_rate)

                optimizer.step()
                lr_scheduler.step()
                accelerator.wait_for_everyone()
                model_time_all += time.time() - model_time_start

# ---------------------------------------------------------------------------
# [upstream train_video_scripts/train_video_ivjoint.py lines 856-878] — Scheduler(...) build with flow_shift from config
# ---------------------------------------------------------------------------
    # 2. build scheduler
    train_diffusion = Scheduler(
        str(config.scheduler.train_sampling_steps),
        noise_schedule=config.scheduler.noise_schedule,
        predict_flow_v=config.scheduler.predict_flow_v,
        learn_sigma=learn_sigma,
        pred_sigma=pred_sigma,
        snr=config.train.snr_loss,
        flow_shift=config.scheduler.flow_shift,
    )
    predict_info = (
        f"flow-prediction: {config.scheduler.predict_flow_v}, noise schedule: {config.scheduler.noise_schedule}"
    )
    if "flow" in config.scheduler.noise_schedule:
        predict_info += f", flow shift: {config.scheduler.flow_shift}"
        if config.scheduler.inference_flow_shift is not None:
            predict_info += f", inference flow shift: {config.scheduler.inference_flow_shift}"
    if config.scheduler.weighting_scheme in ["logit_normal", "mode"]:
        predict_info += (
            f", flow weighting: {config.scheduler.weighting_scheme}, "
            f"logit-mean: {config.scheduler.logit_mean}, logit-std: {config.scheduler.logit_std}"
        )
    logger.info(predict_info)

