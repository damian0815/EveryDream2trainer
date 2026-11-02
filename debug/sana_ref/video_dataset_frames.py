# =============================================================================
# VENDORED REFERENCE — NVlabs/Sana official video training (Apache-2.0)
# -----------------------------------------------------------------------------
# Purpose: hand-vendored ground-truth for the 1:1 comparison harness
# (bead EveryDream2trainer-2up / 2up.3; see doc/SANA_VIDEO_DEBUG.md).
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
# Extracted:        2026-11-02
# =============================================================================

# Comparison area: frame decode + normalization for harness stages 1-2
# (bead 2up.3). KEY FACTS at the pinned commit:
#   * SanaZipDataset.getdata decodes .mp4 entries via imageio pyav — a FULL
#     decode, then keeps the FIRST num_frames consecutive frames
#     (`frame_data = frame_data[: self.num_frames]`); NO start offset, NO
#     linspace/resample (resample_fps: false), NO time jitter. ED by contrast
#     starts ~1 s into the clip, resamples with np.linspace over
#     train_duration_frames, and jitters interior indices ±20%.
#   * Transform (both dataset getdata and read_video_from_path): uint8
#     (T,H,W,C) -> permute (T,C,H,W) -> ToTensorVideo (float()/255, stays
#     (T,C,H,W)) -> ResizeCrop = resize_crop_to_fill (scale by the LARGER
#     ratio with torch bilinear align_corners=False, then edge-aligned crop,
#     NOT random) -> Normalize([0.5]*3,[0.5]*3) -> float32 in [-1,1].
#     ED resizes cv2.INTER_LINEAR on UINT8 after a triangular random crop.
#   * train step later permutes the collated batch (B,F,C,H,W) -> (B,C,F,H,W)
#     for the VAE (vendored in train_step.py lines 348-388).

# ---------------------------------------------------------------------------
# [upstream diffusion/data/datasets/video/sana_video_data.py lines 332-346] — getdata: fps=16 constant + pyav decode + first-N-frames slice
# ---------------------------------------------------------------------------
        fps = 16
        unimatch_ratio = 16 / fps

        # media data
        with z.open(data["key"] + ext, "r") as f:
            if ext in [".jpg", ".png", ".jpeg", ".webp"]:
                frame_data = iio.imread(f)
            elif ext == ".mp4":
                frame_data = iio.imread(f, plugin="pyav")
            elif ext == ".npy":
                frame_data = np.load(f)
                if "z" in frame_data:
                    frame_data = frame_data["z"]

        frame_data = frame_data[: self.num_frames]

# ---------------------------------------------------------------------------
# [upstream diffusion/data/datasets/video/sana_video_data.py lines 382-397] — getdata: transform compose + vframes (T,C,H,W) float [-1,1]
# ---------------------------------------------------------------------------
        # transform
        if self.load_vae_feat:
            vframes = torch.from_numpy(frame_data).clone()  # C,F,H,W
        else:
            self.transform = T.Compose(
                [
                    ToTensorVideo(),  # TCHW
                    ResizeCrop(closest_size),
                    T.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5], inplace=True),
                ]
            )

            vframes = torch.from_numpy(frame_data).clone().permute(0, 3, 1, 2)
            vframes = self.transform(vframes)

        attention_mask = torch.ones(1, 1, self.max_length, dtype=torch.int16)  # 1x1xT

# ---------------------------------------------------------------------------
# [upstream diffusion/data/transforms.py lines 39-72] — crop / resize / resize_crop_to_fill
# ---------------------------------------------------------------------------
def crop(clip, i, j, h, w):
    """
    Args:
        clip (torch.tensor): Video clip to be cropped. Size is (T, C, H, W)
    """
    if len(clip.size()) != 4:
        raise ValueError("clip should be a 4D tensor")
    return clip[..., i : i + h, j : j + w]


def resize(clip, target_size, interpolation_mode):
    if len(target_size) != 2:
        raise ValueError(f"target size should be tuple (height, width), instead got {target_size}")
    return torch.nn.functional.interpolate(clip, size=target_size, mode=interpolation_mode, align_corners=False)


def resize_crop_to_fill(clip, target_size):
    if not _is_tensor_video_clip(clip):
        raise ValueError("clip should be a 4D torch.tensor")
    h, w = clip.size(-2), clip.size(-1)
    th, tw = target_size[0], target_size[1]
    rh, rw = th / h, tw / w
    if rh > rw:
        sh, sw = th, round(w * rh)
        clip = resize(clip, (sh, sw), "bilinear")
        i = 0
        j = int(round(sw - tw) / 2.0)
    else:
        sh, sw = round(h * rw), tw
        clip = resize(clip, (sh, sw), "bilinear")
        i = int(round(sh - th) / 2.0)
        j = 0
    assert i + th <= clip.size(-2) and j + tw <= clip.size(-1)
    return crop(clip, i, j, th, tw)

# ---------------------------------------------------------------------------
# [upstream diffusion/data/transforms.py lines 94-127] — to_tensor / ToTensorVideo
# ---------------------------------------------------------------------------
def to_tensor(clip):
    """
    Convert tensor data type from uint8 to float, divide value by 255.0 and
    permute the dimensions of clip tensor
    Args:
        clip (torch.tensor, dtype=torch.uint8): Size is (T, C, H, W)
    Return:
        clip (torch.tensor, dtype=torch.float): Size is (T, C, H, W)
    """
    _is_tensor_video_clip(clip)
    if not clip.dtype == torch.uint8:
        raise TypeError("clip tensor should have data type uint8. Got %s" % str(clip.dtype))
    # return clip.float().permute(3, 0, 1, 2) / 255.0
    return clip.float() / 255.0


class ToTensorVideo:
    """
    Convert tensor data type from uint8 to float, divide value by 255.0 and
    permute the dimensions of clip tensor
    """

    def __init__(self):
        pass

    def __call__(self, clip):
        """
        Args:
            clip (torch.tensor, dtype=torch.uint8): Size is (T, C, H, W)
        Return:
            clip (torch.tensor, dtype=torch.float): Size is (T, C, H, W)
        """
        return to_tensor(clip)


# ---------------------------------------------------------------------------
# [upstream diffusion/data/transforms.py lines 174-192] — get_closest_ratio / ResizeCrop
# ---------------------------------------------------------------------------
def get_closest_ratio(height: float, width: float, ratios: dict):
    aspect_ratio = height / width
    closest_ratio = min(ratios.keys(), key=lambda ratio: abs(float(ratio) - aspect_ratio))
    return ratios[closest_ratio], float(closest_ratio)


class ResizeCrop:
    def __init__(self, size):
        if isinstance(size, numbers.Number):
            self.size = (int(size), int(size))
        else:
            self.size = size

    def __call__(self, clip):
        clip = resize_crop_to_fill(clip, self.size)
        return clip

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(size={self.size})"

# ---------------------------------------------------------------------------
# [upstream diffusion/data/transforms.py lines 280-299] — read_video_from_path (official local-mp4 decode path)
# ---------------------------------------------------------------------------
def read_video_from_path(path, video_size, num_frames):
    """Decode a local video to normalized ``[T, C, H, W]`` frames."""
    frames = []
    for frame in iio.imiter(path, plugin="pyav"):
        frames.append(frame)
        if len(frames) == num_frames:
            break

    if len(frames) < num_frames:
        raise RuntimeError(f"Short decode: {path} returned {len(frames)} frames, expected at least {num_frames}")

    transform = T.Compose(
        [
            ToTensorVideo(),
            ResizeCrop(video_size),
            T.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5], inplace=True),
        ]
    )
    video = torch.from_numpy(np.stack(frames)).permute(0, 3, 1, 2)
    return transform(video)

# ---------------------------------------------------------------------------
# [upstream diffusion/data/datasets/utils.py lines 568-580] — ASPECT_RATIO_VIDEO_480_MS bucket table (official video aspect selector)
# ---------------------------------------------------------------------------
ASPECT_RATIO_VIDEO_480_MS = {
    "0.5": [448.0, 896.0],
    "0.57": [480.0, 832.0],
    "0.68": [528.0, 768.0],
    "0.78": [560.0, 720.0],
    "1.0": [624.0, 624.0],
    "1.13": [672.0, 592.0],
    "1.29": [720.0, 560.0],
    "1.46": [768.0, 528.0],
    "1.67": [816.0, 496.0],
    "1.75": [832.0, 480.0],
    "2.0": [896.0, 448.0],
}

# ---------------------------------------------------------------------------
# [upstream diffusion/model/gaussian_diffusion.py lines 1052-1066] — _extract_into_tensor (sigma/timestep grid lookup; .float() cast)
# ---------------------------------------------------------------------------
def _extract_into_tensor(arr, timesteps, broadcast_shape):
    """
    Extract values from a 1-D numpy array for a batch of indices.
    :param arr: the 1-D numpy array.
    :param timesteps: a tensor of indices into the array to extract.
    :param broadcast_shape: a larger shape of K dimensions with the batch
                            dimension equal to the length of timesteps.
    :return: a tensor of shape [batch_size, 1, ...] where the shape has K dims.
    """
    timesteps_size = timesteps.size()
    res = th.from_numpy(arr).to(device=timesteps.device)[timesteps.reshape(-1)].float()
    res = res.reshape(timesteps_size)
    while len(res.shape) < len(broadcast_shape):
        res = res[..., None]
    return res + th.zeros(broadcast_shape, device=timesteps.device)

# NOTE (schedule): _extract_into_tensor casts the fp64 numpy grid to fp32,
# so official q_sample coefficients are float32 even though the shifted
# sigma grid lives in numpy float64; SpacedDiffusion.timestep_map is then
# indexed with the LONG timestep tensor (truncating toward zero) — see
# timestep_shift_and_loss.py (_WrappedModel.__call__).
