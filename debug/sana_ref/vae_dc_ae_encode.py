# =============================================================================
# Vendored official Sana IMAGE-side reference: DC-AE (AutoencoderDC) VAE
# encode/decode branch.
# -----------------------------------------------------------------------------
# Upstream: NVlabs/Sana, pinned commit 890e5000edb08ffbdaab3e5b0d6fbe25a8b2b3b7
# (branch main, 2026-10-29).
# License: Apache-2.0.
# Extracted: 2026-11-02 (bead EveryDream2trainer-g12.9).
#
# Sources:
#   diffusion/model/builder.py  get_vae()            lines 210-213
#   diffusion/model/builder.py  vae_encode()         lines 343-347
#   diffusion/model/builder.py  vae_decode()         lines 440-448
#   configs/sana1-5_config/1024ms/Sana_1600M_1024px_AdamW_fsdp.yaml
#       vae.vae_type: AutoencoderDC
#       vae.vae_pretrained: mit-han-lab/dc-ae-f32c32-sana-1.1-diffusers
#       vae.scale_factor: 0.41407
#       vae.sample_posterior: true
#
# NOTE on sample_posterior: the AutoencoderDC branch of vae_encode IGNORES the
# sample_posterior flag and returns ae.encode(images)[0] (the posterior mean /
# deterministic encode). ED's _encode_latents reads encoded.latent (AutoencoderDC
# has .latent) which is the same deterministic mean. So D1 (Wan posterior
# sample-vs-mode) is NOT-APPLICABLE to the image/DC-AE path: DC-AE encode is
# deterministic on both sides. The only scaling convention is
#   z = ae.encode(images) * scaling_factor   (scaling_factor = 0.41407)
# with NO per-channel latent normalization (no latents_mean/std) and NO shift
# factor. This matches ED's image branch:
#   out = latents.to(model.dtype) * model.vae.config.scaling_factor
# (train_sana.py _encode_latents, image branch). Scaling convention = ALREADY-
# CORRECT for image; the DC-AE scaling_factor (0.41407) is read from
# vae.config.scaling_factor on both sides.
# =============================================================================

# --- upstream diffusion/model/builder.py lines 210-213 (get_vae, AutoencoderDC) ---
    elif "AutoencoderDC" in name:
        print(colored(f"[AutoencoderDC] Loading model from {model_path}", attrs=["bold"]))
        dc_ae = AutoencoderDC.from_pretrained(model_path).to(device).eval()
        return dc_ae.to(dtype)

# --- upstream diffusion/model/builder.py lines 343-347 (vae_encode, AutoencoderDC) ---
    elif "AutoencoderDC" in name:
        ae = vae
        scaling_factor = ae.config.scaling_factor if ae.config.scaling_factor else 0.41407
        z = ae.encode(images.to(device))[0]
        z = z * scaling_factor

# --- upstream diffusion/model/builder.py lines 440-448 (vae_decode, AutoencoderDC) ---
    elif "AutoencoderDC" in name:
        ae = vae
        scaling_factor = ae.config.scaling_factor if ae.config.scaling_factor else 0.41407
        try:
            samples = ae.decode(latent / scaling_factor, return_dict=False)[0]
        except torch.cuda.OutOfMemoryError as e:
            print("Warning: Ran out of memory when regular VAE decoding, retrying with tiled VAE decoding.")
            ae.enable_tiling(tile_sample_min_height=1024, tile_sample_min_width=1024)
            samples = ae.decode(latent / scaling_factor, return_dict=False)[0]
