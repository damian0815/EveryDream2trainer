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

# Comparison area 3: Wan2.1 VAE encode path used by official video training.
# KEY FACTS:
#   * vae_type: WanVAE with weight_dtype: float32 (config yaml) — the VAE runs
#     fp32 (WanVAE.encode wraps in autocast(dtype=self.dtype)).
#   * Per-channel latent normalization happens INSIDE the wrapper:
#     WanVAE_.encode returns scale[0/1]-normalized MU — i.e. (mu - mean) / std
#     with the hardcoded 16-channel mean/std below. NO posterior sampling in
#     training (mode, deterministic given input); builder.vae_encode just stacks.
#   * There is NO scaling_factor anywhere for WanVAE — normalization IS the scale.
#   * vae_encode() returns z cast back to the input dtype (float32 here).

# ---------------------------------------------------------------------------
# [upstream diffusion/model/builder.py lines 193-193] — get_vae signature
# ---------------------------------------------------------------------------
def get_vae(name, model_path, device="cuda", dtype=None, config=None):

# ---------------------------------------------------------------------------
# [upstream diffusion/model/builder.py lines 214-223] — get_vae WanVAE branch (dtype= passed from config weight_dtype)
# ---------------------------------------------------------------------------
    elif "WanVAE" in name:
        assert config is not None, "config.vae is required for WanVAE"
        print(colored(f"[WanVAE] Loading model from {model_path}", attrs=["bold"]))
        vae = WanVAE(
            z_dim=config.vae_latent_dim,
            vae_pth=config.vae_pretrained,
            dtype=dtype,
            device=device,
        )
        return vae

# ---------------------------------------------------------------------------
# [upstream diffusion/model/builder.py lines 285-290] — vae_encode head (dtype = images.dtype)
# ---------------------------------------------------------------------------
def vae_encode(name, vae, images, sample_posterior=True, device="cuda", cache_key=None, if_cache=False, data_info=None):
    dtype = images.dtype
    if name == "sdxl" or name == "sd3":
        posterior = vae.encode(images.to(device)).latent_dist
        if sample_posterior:
            z = posterior.sample()

# [elide upstream lines 291-347: sdxl/sd3, dc-ae, dc-vae-cache, AutoencoderDC branches — not used]

# ---------------------------------------------------------------------------
# [upstream diffusion/model/builder.py lines 348-391] — vae_encode WanVAE branch (cache + encode + stack; NO latent norm here — it is inside the wrapper)
# ---------------------------------------------------------------------------
    elif "WanVAE" in name:
        ae = vae

        if isinstance(cache_key, list) and ae.cfg.cache_dir is not None:
            cache_file = [os.path.join(ae.cfg.cache_dir, f"{key}.npz") for key in cache_key]
        else:
            cache_file = None

        z = None
        try:
            if data_info is None:
                z = torch.stack([torch.from_numpy(np.load(cf)["z"]).to(device) for cf in cache_file], dim=0)
            elif data_info is not None and data_info.get("zip_file", None) is not None:
                z = []
                for zip_file, key, dataset_name in zip(
                    data_info["zip_file"], data_info["key"], data_info["dataset_name"]
                ):
                    vae_zip_file = os.path.join(ae.cfg.cache_dir, dataset_name, os.path.basename(zip_file))

                    if os.path.exists(vae_zip_file):
                        z_vae_cache = SanaZipDataset.open_zip_file(vae_zip_file)
                        with z_vae_cache.open(key + ".npz", "r") as f:
                            z.append(np.load(f)["z"] if "z" in np.load(f) else np.load(f))
                z = [torch.from_numpy(_z).to(device) for _z in z]
        except:
            z = None

        if z is None or len(z) == 0:
            z = ae.encode(images.to(device))
            if cache_file is not None and if_cache:
                tempdir = os.path.join(ae.cfg.cache_dir, ".tmp")
                os.makedirs(tempdir, exist_ok=True, mode=0o777)
                for i, cf in enumerate(cache_file):
                    if os.path.exists(cf):
                        continue
                    os.makedirs(os.path.dirname(cf), exist_ok=True)
                    with tempfile.NamedTemporaryFile(dir=tempdir) as f:
                        np.savez_compressed(f, z=z[i].float().cpu().numpy())  # bf16 not support for cpu
                        try:
                            os.link(f.name, cf)
                        except:
                            pass

        z = torch.stack(z, dim=0)

# ---------------------------------------------------------------------------
# [upstream diffusion/model/builder.py lines 412-412] — vae_encode return: z.to(dtype)
# ---------------------------------------------------------------------------
    return z.to(dtype)

# ---------------------------------------------------------------------------
# [upstream diffusion/model/wan/vae.py lines 480-521] — WanVAE_.encode/decode: chunked 1+4-frame temporal pattern, returns normalized mu
# ---------------------------------------------------------------------------
    def encode(self, x, scale):
        self.clear_cache()
        ## cache
        t = x.shape[2]
        iter_ = 1 + (t - 1) // 4
        for i in range(iter_):
            self._enc_conv_idx = [0]
            if i == 0:
                out = self.encoder(x[:, :, :1, :, :], feat_cache=self._enc_feat_map, feat_idx=self._enc_conv_idx)
            else:
                out_ = self.encoder(
                    x[:, :, 1 + 4 * (i - 1) : 1 + 4 * i, :, :],
                    feat_cache=self._enc_feat_map,
                    feat_idx=self._enc_conv_idx,
                )
                out = torch.cat([out, out_], 2)
        mu, log_var = self.conv1(out).chunk(2, dim=1)
        if isinstance(scale[0], torch.Tensor):
            mu = (mu - scale[0].view(1, self.z_dim, 1, 1, 1)) * scale[1].view(1, self.z_dim, 1, 1, 1)
        else:
            mu = (mu - scale[0]) * scale[1]
        self.clear_cache()
        return mu

    def decode(self, z, scale):
        self.clear_cache()
        # z: [b,c,t,h,w]
        if isinstance(scale[0], torch.Tensor):
            z = z / scale[1].view(1, self.z_dim, 1, 1, 1) + scale[0].view(1, self.z_dim, 1, 1, 1)
        else:
            z = z / scale[1] + scale[0]
        iter_ = z.shape[2]
        x = self.conv2(z)
        for i in range(iter_):
            self._conv_idx = [0]
            if i == 0:
                out = self.decoder(x[:, :, i : i + 1, :, :], feat_cache=self._feat_map, feat_idx=self._conv_idx)
            else:
                out_ = self.decoder(x[:, :, i : i + 1, :, :], feat_cache=self._feat_map, feat_idx=self._conv_idx)
                out = torch.cat([out, out_], 2)
        self.clear_cache()
        return out

# ---------------------------------------------------------------------------
# [upstream diffusion/model/wan/vae.py lines 574-660] — WanVAE wrapper: hardcoded per-channel mean/std, scale=[mean, 1/std], fp autocast
# ---------------------------------------------------------------------------
class WanVAEConfig:
    # cache_dir
    cache_dir: Optional[str] = None


class WanVAE:
    def __init__(self, z_dim=16, vae_pth="cache/vae_step_411000.pth", dtype=torch.float, device="cuda"):
        self.dtype = dtype
        self.device = device
        self.cfg: WanVAEConfig = OmegaConf.to_object(OmegaConf.structured(WanVAEConfig))

        mean = [
            -0.7571,
            -0.7089,
            -0.9113,
            0.1075,
            -0.1745,
            0.9653,
            -0.1517,
            1.5508,
            0.4134,
            -0.0715,
            0.5517,
            -0.3632,
            -0.1922,
            -0.9497,
            0.2503,
            -0.2921,
        ]
        std = [
            2.8184,
            1.4541,
            2.3275,
            2.6558,
            1.2196,
            1.7708,
            2.6052,
            2.0743,
            3.2687,
            2.1526,
            2.8652,
            1.5579,
            1.6382,
            1.1253,
            2.8251,
            1.9160,
        ]
        self.mean = torch.tensor(mean, dtype=dtype, device=device)
        self.std = torch.tensor(std, dtype=dtype, device=device)
        self.scale = [self.mean, 1.0 / self.std]

        # init model
        self.model = (
            _video_vae(
                pretrained_path=vae_pth,
                z_dim=z_dim,
            )
            .eval()
            .requires_grad_(False)
            .to(device)
        )

    def to(self, device):
        self.device = device
        self.model.to(device)
        self.mean = self.mean.to(device)
        self.std = self.std.to(device)
        self.scale = [self.mean, 1.0 / self.std]

    def encode(self, videos):
        """
        videos: A list of videos each with shape [C, T, H, W].
        """
        with amp.autocast(dtype=self.dtype):
            return [self.model.encode(u.unsqueeze(0), self.scale).float().squeeze(0) for u in videos]

    def decode(self, zs):
        with amp.autocast(dtype=self.dtype):
            return [self.model.decode(u.unsqueeze(0), self.scale).float().clamp_(-1, 1).squeeze(0) for u in zs]

# ---------------------------------------------------------------------------
# [upstream diffusion/model/utils.py lines 182-190] — get_weight_dtype: 'float32' -> torch.float32 for the VAE
# ---------------------------------------------------------------------------
def get_weight_dtype(mixed_precision):
    if mixed_precision in ["fp16", "float16"]:
        return torch.float16
    elif mixed_precision in ["bf16", "bfloat16"]:
        return torch.bfloat16
    elif mixed_precision in ["fp32", "float32", "float"]:
        return torch.float32
    else:
        raise ValueError(f"weigh precision {mixed_precision} is not defined")

