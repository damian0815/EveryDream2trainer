#!/usr/bin/env python3
# =============================================================================
# OFFICIAL-SIDE HARNESS RUNNER — bead EveryDream2trainer-2up.3
# -----------------------------------------------------------------------------
# The executable counterpart of the vendored excerpts in this directory: it
# reconstructs the official NVlabs/Sana `train_video_ivjoint.py` per-step
# INPUTS (Apache-2.0, pinned commit 890e5000edb08ffbdaab3e5b0d6fbe25a8b2b3b7)
# for one local clip and writes the same 10 stage dumps the ED side writes
# with --debug_dump_dir, so scripts/sana_stage_diff.py can diff them.
#
# Upstream license: Apache-2.0 (NVlabs/Sana). This file is original harness
# code that mirrors vendored excerpts line-for-line; each mirror cites the
# excerpt file + upstream path/lines.
#
# Import policy: nothing in train_sana.py/core/model/data/optimizer imports
# from debug/sana_ref — this file may import repo code (utils.stage_dump) to
# guarantee schema identity, never the reverse.
#
# Deviations from the literal upstream program (documented + measured):
#   * VAE/transformer/tokenizer weights come from the local diffusers port
#     (Efficient-Large-Model/SANA-Video_2B_480p_diffusers) instead of the
#     NVlabs .pth files (not present on the box); math (fp32 VAE, in-wrapper
#     (mu-mean)/std, mode not sample, fp32 masters + bf16 autocast,
#     .long()-truncated model timestep) follows the vendored excerpts.
#   * Stage 9 runs the diffusers SanaVideoTransformer3DModel port (same
#     weights/architecture as SanaMSVideo) because the NVlabs model class +
#     null-embed cache are unavailable here; stages 1-8 are the comparison
#     of record, stages 9-10 are conditional on the stage 7/8 inputs.
#   * In-model CFG drop (CaptionEmbedder.token_drop, D6) is set to p=0 for
#     determinism, matching the ED run's --cond_dropout 0.
#   * Single step at global_step 0, batch size 1, no gradient accumulation.
#
# Usage (on the GPU box):
#   python debug/sana_ref/run_official_step.py \
#     --clip "/workspace/color_of_pom/data/firstpart/<file>.mp4" \
#     --caption "<exact ED caption incl. motion-score suffix>" \
#     --target-h 512 --target-w 768 \
#     --timestep-index 401 --flow-shift 3.0 --noise-seed 123 \
#     --weights-dir /workspace/models/Efficient-Large-Model--SANA-Video_2B_480p_diffusers \
#     --dump-dir /workspace/harness04/dumps
# -> writes /workspace/harness04/dumps/official/NN_<stage>[_sub]_KKKK.{pt,json}
# =============================================================================
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
from utils.stage_dump import Stage, set_dump_dir, set_current_step, dump_stage  # noqa: E402

# Official WanVAE hardcoded per-channel latent stats — vendored in
# vae_wan_encode.py [upstream diffusion/model/wan/vae.py lines 574-660].
OFFICIAL_LATENTS_MEAN = [
    -0.7571, -0.7089, -0.9113, 0.1075, -0.1745, 0.9653, -0.1517, 1.5508,
    0.4134, -0.0715, 0.5517, -0.3632, -0.1922, -0.9497, 0.2503, -0.2921,
]
OFFICIAL_LATENTS_STD = [
    2.8184, 1.4541, 2.3275, 2.6558, 1.2196, 1.7708, 2.6052, 2.0743,
    3.2687, 2.1526, 2.8652, 1.5579, 1.6382, 1.1253, 2.8251, 1.9160,
]


def _load_chi_prompt():
    """chi_prompt + model_max_length from the vendored ground-truth config
    (config_sana_video_2b_480p.yaml)."""
    cfg_path = Path(__file__).resolve().parent / "config_sana_video_2b_480p.yaml"
    try:
        import yaml
        cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    except ImportError:
        from omegaconf import OmegaConf
        cfg = OmegaConf.to_container(OmegaConf.load(cfg_path), resolve=True)
    return cfg["text_encoder"]["chi_prompt"], cfg["text_encoder"]["model_max_length"]


def _fp(cls, weights_dir, subfolder, dtype):
    """from_pretrained with dtype kwarg back/for-compat (transformers v5 vs diffusers)."""
    try:
        return cls.from_pretrained(weights_dir, subfolder=subfolder, torch_dtype=dtype)
    except TypeError:
        return cls.from_pretrained(weights_dir, subfolder=subfolder, dtype=dtype)


# --- stage 1: official frame decode ------------------------------------------
# Mirrors transforms.py read_video_from_path (video_dataset_frames.py, upstream
# diffusion/data/transforms.py lines 280-299): imageio pyav decode, keep the
# FIRST num_frames consecutive frames (also getdata's frame_data[:num_frames]).
def decode_first_frames(clip: str, num_frames: int) -> np.ndarray:
    import imageio.v3 as iio
    frames = []
    for frame in iio.imiter(clip, plugin="pyav"):
        frames.append(frame)
        if len(frames) == num_frames:
            break
    if len(frames) < num_frames:
        raise RuntimeError(f"Short decode: {clip} returned {len(frames)} frames, need {num_frames}")
    return np.stack(frames)  # (F,H,W,C) uint8


# --- stage 2: official transform ----------------------------------------------
# Mirrors getdata's compose (video_dataset_frames.py, sana_video_data.py
# 382-397): ToTensorVideo (float/255, (T,C,H,W)) -> ResizeCrop =
# resize_crop_to_fill (transforms.py 55-72) -> Normalize(0.5, 0.5).
def official_resize_crop_to_fill(clip: torch.Tensor, th: int, tw: int) -> torch.Tensor:
    h, w = clip.size(-2), clip.size(-1)
    rh, rw = th / h, tw / w
    if rh > rw:
        sh, sw = th, round(w * rh)
        clip = torch.nn.functional.interpolate(clip, size=(sh, sw), mode="bilinear", align_corners=False)
        i, j = 0, int(round(sw - tw) / 2.0)
    else:
        sh, sw = round(h * rw), tw
        clip = torch.nn.functional.interpolate(clip, size=(sh, sw), mode="bilinear", align_corners=False)
        i, j = int(round(sh - th) / 2.0), 0
    return clip[..., i:i + th, j:j + tw]


def official_normalize(vframes: torch.Tensor) -> torch.Tensor:
    return (vframes - 0.5) / 0.5  # T.Normalize([0.5]*3,[0.5]*3) broadcast on (T,C,H,W)


# --- stages 6a: official training schedule ------------------------------------
# Mirrors iddpm.Scheduler -> SpacedDiffusion (timestep_shift_and_loss.py,
# respace.py 533-608 + gaussian_diffusion.py 142-148, 230-245):
# linear_flow betas = linspace(1.0, 0.001, 1000); sigmas = 1 - betas (ASCENDING
# {0, 0.001, ..., 0.999}); shifted sigma' = s*sig / (1 + (s-1)*sig); model
# timestep = sigma'*1000 indexed via a LONG tensor (truncates toward zero,
# _WrappedModel.__call__). q_sample coefficients are cast .float() by
# _extract_into_tensor (video_dataset_frames.py, gd 1052-1066).
def official_sigma_grids(flow_shift: float, num_steps: int = 1000):
    betas = np.linspace(1.0, 0.001, num_steps)
    sigmas = 1.0 - betas
    shifted = flow_shift * sigmas / (1.0 + (flow_shift - 1.0) * sigmas)
    return sigmas, shifted, shifted * num_steps  # base (unused), sigma', timestep_map


# --- stage 8: official gemma text encode --------------------------------------
# Mirrors train_video_ivjoint.py 402-434 (train_step.py): chi prepend,
# padding="max_length" to num_chi_tokens + model_max_length - 2,
# select_index = [0] + range(-model_max_length+1, 0). Builder loads
# AutoModelForCausalLM bf16 .get_decoder() == Gemma2Model (the port's
# text_encoder IS the decoder; text_encoder_gemma.py 46-84). No lowercasing.
def official_text_encode(tokenizer, text_encoder, caption, device, dtype,
                         chi_prompt, model_max_length):
    chi = "\n".join(chi_prompt)
    prompt = [chi + caption]
    num_sys_prompt_tokens = len(tokenizer.encode(chi))
    max_length_all = num_sys_prompt_tokens + model_max_length - 2
    txt = tokenizer(prompt, padding="max_length", max_length=max_length_all,
                    truncation=True, return_tensors="pt").to(device)
    select_index = [0] + list(range(-model_max_length + 1, 0))
    y = text_encoder(txt.input_ids, attention_mask=txt.attention_mask)[0][:, None][:, :, select_index]
    y_mask = txt.attention_mask[:, None, None][:, :, :, select_index]
    return y[:, 0], y_mask[:, 0, 0], {"max_length_all": max_length_all,
                                      "num_chi_tokens": num_sys_prompt_tokens}


def run_image_mode(args) -> None:
    '''SANA 1.5 image path (bead g12.9): reconstructs the official
    train_scripts/train.py per-step inputs for one image and writes the same
    stage dumps as --debug_dump_dir on the ED side (image mode).'''
    import yaml
    from PIL import Image as PILImage

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    if getattr(args, "no_tf32", False):
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_num_threads(1)
    set_dump_dir(str(Path(args.dump_dir) / "official"))
    set_current_step(0)

    # Load image config for chi_prompt / model_max_length.
    cfg_path = Path(__file__).resolve().parent / "config_sana_image_1_5_1024.yaml"
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    chi_prompt = cfg["text_encoder"]["chi_prompt"]
    model_max_length = cfg["text_encoder"]["model_max_length"]
    flow_shift = float(cfg["scheduler"]["flow_shift"]) if args.flow_shift is None else args.flow_shift
    if args.flow_shift is not None:
        flow_shift = args.flow_shift

    target_h, target_w = args.target_h, args.target_w

    # stage 1 (image mode): official default_train transform =
    # resize_crop_to_fill_image (BICUBIC) + ToTensor + Normalize(0.5).
    # Mirrors diffusion/data/transforms.py read_image_from_path.
    def resize_crop_to_fill_image(pil_image, image_size):
        w, h = pil_image.size
        th, tw = image_size
        rh, rw = th / h, tw / w
        if rh > rw:
            sh, sw = th, round(w * rh)
            image = pil_image.resize((sw, sh), PILImage.BICUBIC)
            i = 0
            j = int(round((sw - tw) / 2.0))
        else:
            sh, sw = round(h * rw), tw
            image = pil_image.resize((sw, sh), PILImage.BICUBIC)
            i = int(round((sh - th) / 2.0))
            j = 0
        arr = __import__("numpy").array(image)
        assert i + th <= arr.shape[0] and j + tw <= arr.shape[1]
        return PILImage.fromarray(arr[i:i + th, j:j + tw])

    pil = PILImage.open(args.image).convert("RGB")
    pil = resize_crop_to_fill_image(pil, (target_h, target_w))
    arr = __import__("numpy").array(pil).astype("float32") / 255.0
    img = torch.from_numpy(arr).permute(2, 0, 1)  # (C,H,W)
    img = (img - 0.5) / 0.5  # Normalize
    dump_stage(img, Stage.FRAMES_NORMALIZED, extra={"image_mode": True})
    # batched (B,C,H,W)
    image_batch = img.unsqueeze(0).to(device)

    # stage 3 — VAE encode raw (AutoencoderDC deterministic: ae.encode()[0]).
    from diffusers import AutoencoderDC
    vae = _fp(AutoencoderDC, args.weights_dir, "vae", torch.float32).to(device).eval()
    scaling_factor = vae.config.scaling_factor if vae.config.scaling_factor else 0.41407
    with torch.no_grad():
        z_raw = vae.encode(image_batch.to(torch.float32))[0]
    dump_stage(z_raw, Stage.VAE_ENCODE_RAW, extra={"is_video": False, "vae_dtype": "float32"})

    # stage 4 — latents scaled.
    z0 = z_raw * scaling_factor
    dump_stage(z0, Stage.LATENTS_SCALED, extra={"image_latent_norm": "dc-ae-scaling", "scaling_factor": float(scaling_factor)})

    # stage 5 — noise.
    gen = torch.Generator(device=device).manual_seed(args.noise_seed)
    noise = torch.randn(z0.shape, generator=gen, dtype=torch.float32, device=device)
    dump_stage(noise, Stage.NOISE, extra={"harness_seed": args.noise_seed})

    # stage 6 — timestep. Use fixed index parity (ours i == official i+1).
    _, sigmas_shifted, timestep_map = official_sigma_grids(flow_shift)
    t_idx = args.timestep_index
    sigma = torch.tensor([float(sigmas_shifted[t_idx])], dtype=torch.float32, device=device)
    new_ts = torch.tensor([int(timestep_map[t_idx])], dtype=torch.long, device=device)
    dump_stage(new_ts, Stage.TIMESTEPS_SIGMA, sub="t", extra={"flow_shift": flow_shift, "official_index": t_idx})
    dump_stage(sigma, Stage.TIMESTEPS_SIGMA, sub="sigma", extra={"flow_shift": flow_shift})

    # stage 7 — q_sample (4D).
    alphas = torch.tensor([1.0 - float(sigmas_shifted[t_idx])], dtype=torch.float32, device=device)
    x_t = alphas.view(-1, 1, 1, 1) * z0 + sigma.view(-1, 1, 1, 1) * noise
    dump_stage(x_t, Stage.NOISY_LATENTS)

    # stage 8 — gemma text encode (CHI + max_length pad + select_index, bf16, no lowercase).
    from transformers import AutoModel, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(Path(args.weights_dir) / "tokenizer")
    tok.padding_side = "right"
    te = _fp(AutoModel, args.weights_dir, "text_encoder", torch.bfloat16).to(device).eval()
    chi = "\n".join(chi_prompt)
    caption = args.caption
    prompt = [chi + caption]
    num_sys_prompt_tokens = len(tok.encode(chi))
    max_length_all = num_sys_prompt_tokens + model_max_length - 2
    txt = tok(prompt, padding="max_length", max_length=max_length_all, truncation=True, return_tensors="pt").to(device)
    select_index = [0] + list(range(-model_max_length + 1, 0))
    with torch.no_grad():
        y = te(txt.input_ids, attention_mask=txt.attention_mask)[0][:, None][:, :, select_index]
        y_mask = txt.attention_mask[:, None, None][:, :, :, select_index]
    y = y[:, 0].to(torch.bfloat16)
    y_mask = y_mask[:, 0, 0]
    dump_stage(y, Stage.PROMPT_EMBEDS, extra={"captions": [caption], "padding": "max_length", "chi": True, "max_length_all": max_length_all, "num_chi_tokens": num_sys_prompt_tokens})
    dump_stage(y_mask, Stage.PROMPT_EMBEDS, sub="mask")
    del te
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # stage 9 — transformer prediction (fp32 masters + bf16 autocast).
    from diffusers import SanaTransformer2DModel
    tf = _fp(SanaTransformer2DModel, args.weights_dir, "transformer", torch.float32).to(device).eval()
    with torch.no_grad(), torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
        pred = tf(hidden_states=x_t,
                  encoder_hidden_states=y.to(torch.float32),
                  timestep=new_ts.to(torch.float32),
                  encoder_attention_mask=y_mask.to(torch.long)).sample
    dump_stage(pred, Stage.MODEL_PRED, extra={"weights": "fp32-autocast-bf16", "timestep": "official-long-trunc"})
    del tf
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # stage 10 — target + loss.
    target = noise - z0
    loss_full = (target - pred.to(target.dtype)) ** 2
    dump_stage(target, Stage.LOSS_TARGET)
    dump_stage(loss_full, Stage.LOSS_TARGET, sub="loss")

    summary = {
        "image": args.image,
        "caption": caption,
        "target_hw": [target_h, target_w],
        "flow_shift": flow_shift,
        "timestep_index_official": t_idx,
        "sigma_shifted": float(sigma[0]),
        "model_timestep_truncated": int(new_ts[0]),
        "noise_seed": args.noise_seed,
        "loss_scalar_mean_flat": float(loss_full.mean()),
        "mode": "image",
    }
    out = Path(args.dump_dir) / "official" / "runner_summary.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print("official-side image step complete")

    del vae
    if device.type == "cuda":
        torch.cuda.empty_cache()

def main() -> None:
    ap = argparse.ArgumentParser(description="Official-side one-step harness run (bead 2up.3)")
    ap.add_argument("--clip", default=None, help="local mp4 (same file the ED run used) (video mode)")
    ap.add_argument("--image", default=None, help="local image file (image mode); if set, runs the SANA 1.5 image path instead of video")
    ap.add_argument("--caption", required=True,
                    help="exact caption string the ED run fed the encoder "
                         "(read it from the ED stage-8 sidecar 'extra.captions[0]')")
    ap.add_argument("--target-h", type=int, required=True)
    ap.add_argument("--target-w", type=int, required=True)
    ap.add_argument("--num-frames", type=int, default=81)
    ap.add_argument("--timestep-index", type=int, required=True,
                    help="index into the official ascending sigma grid; ED harness "
                         "--sana_fixed_timesteps i maps to official index i+1")
    ap.add_argument("--flow-shift", type=float, default=3.0)
    ap.add_argument("--noise-seed", type=int, required=True,
                    help="must equal ED --sana_harness_noise_seed")
    ap.add_argument("--weights-dir", required=True)
    ap.add_argument("--dump-dir", required=True, help="parent dir; writes <dump-dir>/official")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--no-tf32", action="store_true",
                    help="disable TF32 for cudnn convs + cuda matmuls (pair with ED "
                         "--sana_harness_no_tf32) to isolate pipeline math from cuDNN "
                         "algo/rounding variance")
    args = ap.parse_args()

    if args.image is not None:
        run_image_mode(args)
        return
    if args.clip is None:
        ap.error("--clip is required in video mode")

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    if args.no_tf32:
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cuda.matmul.allow_tf32 = False
    # torch's CPU bilinear resize is thread-count dependent (empirically 1-ulp
    # shifts between 1 and 24 threads, bd 2up.3); ED computes its frames
    # transform inside DataLoader workers, which PyTorch pins to 1 intra-op
    # thread — match that here so stages 1-2 dump bit-identically.
    torch.set_num_threads(1)
    set_dump_dir(str(Path(args.dump_dir) / "official"))
    set_current_step(0)

    # stage 1 — decoded raw frames after pyav (uint8 (F,H,W,C))
    frame_data = decode_first_frames(args.clip, args.num_frames)
    dump_stage(frame_data, Stage.FRAMES_PYAV,
               extra={"pathname": args.clip, "frames_mode": "official-runner"})

    # stage 2 — normalized [-1,1] float32 (C,F,H,W)  [dump layout == ED collate]
    vframes = torch.from_numpy(frame_data).clone().permute(0, 3, 1, 2)  # (T,C,H,W) uint8
    vframes = vframes.float() / 255.0                                   # ToTensorVideo
    vframes = official_resize_crop_to_fill(vframes, args.target_h, args.target_w)  # ResizeCrop
    vframes = official_normalize(vframes)                               # Normalize(0.5)
    dump_stage(vframes.permute(1, 0, 2, 3), Stage.FRAMES_NORMALIZED,
               extra={"frames_mode": "official-runner"})

    # train step feeds the VAE batch[0].permute(0,2,1,3,4): (B,F,C,H,W)->(B,C,F,H,W)
    video_batch = vframes.unsqueeze(0).permute(0, 2, 1, 3, 4).to(device)  # (B,C,F,H,W)

    # stage 3 — VAE encode raw mu (posterior mode). Official WanVAE.encode runs
    # fp32 and returns (mu-mean)/std INSIDE the wrapper; the pre-norm tensor is
    # the mu itself (vae_wan_encode.py; builder vae_encode returns fp32).
    from diffusers import AutoencoderKLWan
    vae = _fp(AutoencoderKLWan, args.weights_dir, "vae", torch.float32).to(device).eval()
    with torch.no_grad():
        posterior = vae.encode(video_batch).latent_dist
        z_mu = posterior.mode()
    dump_stage(z_mu, Stage.VAE_ENCODE_RAW, extra={"is_video": True, "vae_dtype": "float32"})

    # stage 4 — official per-channel latent normalization (hardcoded stats).
    mean = torch.tensor(OFFICIAL_LATENTS_MEAN, dtype=torch.float32, device=device).view(1, 16, 1, 1, 1)
    std = torch.tensor(OFFICIAL_LATENTS_STD, dtype=torch.float32, device=device).view(1, 16, 1, 1, 1)
    cfg_mean = list(getattr(vae.config, "latents_mean", []) or [])
    cfg_std = list(getattr(vae.config, "latents_std", []) or [])
    norm_src = "official-hardcoded"
    if cfg_mean and not np.allclose(cfg_mean, OFFICIAL_LATENTS_MEAN, atol=1e-4):
        print(f"NOTE: port vae.config.latents_mean differs from official hardcoded: {cfg_mean}")
    z0 = (z_mu - mean) / std
    dump_stage(z0, Stage.LATENTS_SCALED,
               extra={"video_latent_norm": "wan-hardcoded", "latent_sample": "mode",
                      "norm_source": norm_src})
    del vae, posterior, z_mu
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # stage 5 — noise: fp32 randn_like(clean fp32) from a seeded generator
    # (official: randn_like(x_start) on the global stream; harness pins it).
    gen = torch.Generator(device=device).manual_seed(args.noise_seed)
    noise = torch.randn(z0.shape, generator=gen, dtype=torch.float32, device=device)
    dump_stage(noise, Stage.NOISE, extra={"hungarian_matched": False,
                                          "harness_seed": args.noise_seed})

    # stage 6 — timestep index -> shifted sigma + truncated model timestep.
    _, sigmas_shifted, timestep_map = official_sigma_grids(args.flow_shift)
    t_idx = torch.tensor([args.timestep_index], dtype=torch.long, device=device)
    sigma = (torch.from_numpy(sigmas_shifted).to(device)[t_idx]).float()  # _extract_into_tensor
    # _WrappedModel: map cast to timestep dtype (long) => truncation toward zero
    new_ts = torch.from_numpy(timestep_map).to(device=device, dtype=torch.long)[t_idx]
    dump_stage(new_ts, Stage.TIMESTEPS_SIGMA, sub="t",
               extra={"flow_shift": args.flow_shift, "official_index": args.timestep_index})
    dump_stage(sigma, Stage.TIMESTEPS_SIGMA, sub="sigma",
               extra={"flow_shift": args.flow_shift})

    # stage 7 — q_sample: x_t = (1-sigma')*x0 + sigma'*noise, fp32
    alphas = (torch.from_numpy(1.0 - sigmas_shifted).to(device)[t_idx]).float()
    x_t = alphas.view(-1, 1, 1, 1, 1) * z0 + sigma.view(-1, 1, 1, 1, 1) * noise
    dump_stage(x_t, Stage.NOISY_LATENTS)

    # stage 8 — gemma embeds (bf16, CHI + max_length pad + select_index)
    from transformers import AutoModel, AutoTokenizer
    chi_prompt, model_max_length = _load_chi_prompt()
    tok = AutoTokenizer.from_pretrained(Path(args.weights_dir) / "tokenizer")
    tok.padding_side = "right"
    te = _fp(AutoModel, args.weights_dir, "text_encoder", torch.bfloat16).to(device).eval()
    with torch.no_grad():
        y, y_mask, y_info = official_text_encode(tok, te, args.caption, device,
                                                 torch.bfloat16, chi_prompt, model_max_length)
    dump_stage(y, Stage.PROMPT_EMBEDS,
               extra={"captions": [args.caption], "padding": "max_length",
                      "chi": True, **y_info})
    dump_stage(y_mask, Stage.PROMPT_EMBEDS, sub="mask")
    del te
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # stage 9 — transformer prediction: fp32 master weights + bf16 autocast
    # (official Accelerator(mixed_precision="bf16") over an fp32 model;
    # optimizer_dtype_setup.py). Model timestep = truncated integer values.
    from diffusers import SanaVideoTransformer3DModel
    tf = _fp(SanaVideoTransformer3DModel, args.weights_dir, "transformer", torch.float32).to(device).eval()
    with torch.no_grad(), torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
        pred = tf(hidden_states=x_t,
                  encoder_hidden_states=y.to(torch.float32),
                  timestep=new_ts.to(torch.float32),
                  encoder_attention_mask=y_mask.to(torch.long)).sample
    dump_stage(pred, Stage.MODEL_PRED,
               extra={"weights": "fp32-autocast-bf16", "timestep": "official-long-trunc"})
    del tf
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # stage 10 — target and per-element loss (timestep_shift_and_loss.py
    # training_losses: FLOW_VELOCITY target = noise - x_start; unweighted MSE).
    target = noise - z0
    loss_full = (target - pred.to(target.dtype)) ** 2
    dump_stage(target, Stage.LOSS_TARGET)
    dump_stage(loss_full, Stage.LOSS_TARGET, sub="loss")

    summary = {
        "clip": args.clip,
        "caption": args.caption,
        "target_hw": [args.target_h, args.target_w],
        "flow_shift": args.flow_shift,
        "timestep_index_official": args.timestep_index,
        "sigma_shifted": float(sigma[0]),
        "model_timestep_truncated": int(new_ts[0]),
        "noise_seed": args.noise_seed,
        "loss_scalar_mean_flat": float(loss_full.mean()),
        "deviations": "see file header",
    }
    out = Path(args.dump_dir) / "runner_summary.json"
    out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print("official-side step complete")


if __name__ == "__main__":
    main()
