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

# Comparison area 4: Gemma-2 text encoding for video training.
# KEY FACTS:
#   * Text encoder: gemma-2-2b-it (from Efficient-Large-Model/gemma-2-2b-it
#     mirror), loaded bf16 via AutoModelForCausalLM...get_decoder(), NO quantization.
#   * tokenizer.padding_side = "right"; tokenizer(padding="max_length",
#     max_length=max_length_all, truncation=True). NO padding="longest".
#   * max_length_all = 300 without chi_prompt; WITH chi_prompt (video config sets
#     it) = len(tokenizer.encode(chi)) + 300 - 2, prompt = chi + caption.
#   * select_index = [0] + range(-299, 0): BOS + LAST 299 tokens of the padded
#     sequence (drops everything between BOS and the tail).
#   * NO prompt lowercasing anywhere on the official video training path
#     (verified: no caption .lower() in train_video_ivjoint.py or diffusion/data/
#     at the pinned commit) — ED's sana_text_encoder.py:89 lowercases unconditionally.
#   * CFG/uncond: model-side. CaptionEmbedder.token_drop replaces whole rows
#     with the learned y_embedding buffer with prob uncond_prob (class_dropout_prob
#     0.1); that buffer is OVERWRITTEN at model init with a precomputed null embed
#     ("", padded to 300, NO select_index applied to null embeds!) saved under
#     null_embed_root. Nothing in the train loop re-encodes "" per step.
#   * Motion score IS injected as caption text by the dataset (SanaZipDataset):
#     suffix " motion score: {int(unimatch_avg * 16/fps)}." with fps hard-wired
#     to 16 — same string format as ED's data/every_dream.py suffix, but the
#     value is per-sample data-driven vs ED's static --default_motion_score 30
#     fallback when the caption lacks the phrase.

# ---------------------------------------------------------------------------
# [upstream diffusion/model/builder.py lines 120-157] — get_tokenizer_and_text_encoder: gemma branch (padding_side right, bf16 get_decoder)
# ---------------------------------------------------------------------------
def get_tokenizer_and_text_encoder(name="T5", device="cuda"):
    text_encoder_dict = {
        "T5": "DeepFloyd/t5-v1_1-xxl",
        "T5-small": "google/t5-v1_1-small",
        "T5-base": "google/t5-v1_1-base",
        "T5-large": "google/t5-v1_1-large",
        "T5-xl": "google/t5-v1_1-xl",
        "T5-xxl": "google/t5-v1_1-xxl",
        "gemma-2b": "google/gemma-2b",
        "gemma-2b-it": "google/gemma-2b-it",
        "gemma-2-2b": "google/gemma-2-2b",
        "gemma-2-2b-it": "Efficient-Large-Model/gemma-2-2b-it",
        "gemma-2-9b": "google/gemma-2-9b",
        "gemma-2-9b-it": "google/gemma-2-9b-it",
        "Qwen2-5-VL-3B-Instruct": "Qwen/Qwen2.5-VL-3B-Instruct",
        "Qwen2-5-VL-7B-Instruct": "Qwen/Qwen2.5-VL-7B-Instruct",
    }
    assert name in list(text_encoder_dict.keys()), f"not support this text encoder: {name}"
    if "T5" in name:
        tokenizer = T5Tokenizer.from_pretrained(text_encoder_dict[name])
        text_encoder = T5EncoderModel.from_pretrained(text_encoder_dict[name], torch_dtype=torch.float16).to(device)
    elif "gemma" in name:
        tokenizer = AutoTokenizer.from_pretrained(text_encoder_dict[name])
        tokenizer.padding_side = "right"
        text_encoder = (
            AutoModelForCausalLM.from_pretrained(text_encoder_dict[name], torch_dtype=torch.bfloat16)
            .get_decoder()
            .to(device)
        )
    elif "Qwen" in name:
        text_handler = QwenVLEmbedder(model_id=text_encoder_dict[name], device=device)
        return None, text_handler
    else:
        print("error load text encoder")
        exit()

    return tokenizer, text_encoder


# ---------------------------------------------------------------------------
# [upstream train_video_scripts/train_video_ivjoint.py lines 1081-1133] — validation embed precompute (gemma + select_index) and NULL embed precompute
# ---------------------------------------------------------------------------
                elif "gemma" in config.text_encoder.text_encoder_name:
                    if not config.text_encoder.chi_prompt:
                        max_length_all = config.text_encoder.model_max_length
                    else:
                        chi_prompt = "\n".join(config.text_encoder.chi_prompt)
                        prompt = chi_prompt + prompt
                        num_sys_prompt_tokens = len(tokenizer.encode(chi_prompt))
                        max_length_all = (
                            num_sys_prompt_tokens + config.text_encoder.model_max_length - 2
                        )  # magic number 2: [bos], [_]

                    txt_tokens = tokenizer(
                        prompt,
                        max_length=max_length_all,
                        padding="max_length",
                        truncation=True,
                        return_tensors="pt",
                    ).to(accelerator.device)
                    select_index = [0] + list(range(-config.text_encoder.model_max_length + 1, 0))
                    caption_emb = text_encoder(txt_tokens.input_ids, attention_mask=txt_tokens.attention_mask)[0][
                        :, select_index
                    ]
                    caption_emb_mask = txt_tokens.attention_mask[:, select_index]
                elif "Qwen" in config.text_encoder.text_encoder_name:
                    with torch.no_grad():
                        y, y_mask = text_encoder.get_prompt_embeds(prompt)
                        y_mask = y_mask[:, None, None]
                else:
                    raise ValueError(f"{config.text_encoder.text_encoder_name} is not supported!!")

                save_dict = {"caption_embeds": caption_emb, "emb_mask": caption_emb_mask}
                torch.save(save_dict, prompt_embed_path)

            if "T5" in config.text_encoder.text_encoder_name:
                null_tokens = tokenizer(
                    "", max_length=max_length, padding="max_length", truncation=True, return_tensors="pt"
                ).to(accelerator.device)
                null_token_emb = text_encoder(null_tokens.input_ids, attention_mask=null_tokens.attention_mask)[0]
            elif "gemma" in config.text_encoder.text_encoder_name:
                null_tokens = tokenizer(
                    "", max_length=max_length, padding="max_length", truncation=True, return_tensors="pt"
                ).to(accelerator.device)
                null_token_emb = text_encoder(null_tokens.input_ids, attention_mask=null_tokens.attention_mask)[0]
            elif "Qwen" in config.text_encoder.text_encoder_name:
                with torch.no_grad():
                    null_token_emb, null_token_mask = text_encoder.get_prompt_embeds("")
                    null_token_mask = null_token_mask[:, None, None]
            else:
                raise ValueError(f"{config.text_encoder.text_encoder_name} is not supported!!")
            torch.save(
                {"uncond_prompt_embeds": null_token_emb, "uncond_prompt_embeds_mask": null_tokens.attention_mask},
                null_embed_path,
            )

# ---------------------------------------------------------------------------
# [upstream diffusion/model/nets/sana_blocks.py lines 1097-1152] — CaptionEmbedder: learned y_embedding buffer + token_drop (CFG dropout in-model)
# ---------------------------------------------------------------------------
class CaptionEmbedder(nn.Module):
    """
    Embeds class labels into vector representations. Also handles label dropout for classifier-free guidance.
    """

    def __init__(
        self,
        in_channels,
        hidden_size,
        uncond_prob,
        act_layer=nn.GELU(approximate="tanh"),
        token_num=120,
    ):
        super().__init__()
        self.y_proj = Mlp(
            in_features=in_channels, hidden_features=hidden_size, out_features=hidden_size, act_layer=act_layer, drop=0
        )
        self.register_buffer("y_embedding", nn.Parameter(torch.randn(token_num, in_channels) / in_channels**0.5))
        self.uncond_prob = uncond_prob

    def initialize_gemma_params(self, model_name="google/gemma-2b-it"):
        num_layers = len(self.custom_gemma_layers)
        text_encoder = AutoModelForCausalLM.from_pretrained(model_name).get_decoder()
        pretrained_layers = text_encoder.layers[-num_layers:]
        for custom_layer, pretrained_layer in zip(self.custom_gemma_layers, pretrained_layers):
            info = custom_layer.load_state_dict(pretrained_layer.state_dict(), strict=False)
            print(f"**** {info} ****")
        print(f"**** Initialized {num_layers} Gemma layers from pretrained model: {model_name} ****")

    def token_drop(self, caption, force_drop_ids=None, y_embedding=None):
        """
        Drops labels to enable classifier-free guidance.
        """
        if force_drop_ids is None:
            drop_ids = torch.rand(caption.shape[0]).cuda() < self.uncond_prob
        else:
            drop_ids = force_drop_ids == 1
        caption = torch.where(drop_ids[:, None, None, None], y_embedding, caption)
        return caption

    def forward(self, caption, train, force_drop_ids=None, mask=None):
        y_embedding = self.y_embedding
        if train:
            if caption.shape[-2] < self.y_embedding.shape[-2]:
                y_embedding = self.y_embedding[: caption.shape[-2], :]
            else:
                assert (
                    caption.shape[2:] == self.y_embedding.shape
                ), f"caption.shape: {caption.shape}, self.y_embedding.shape: {self.y_embedding.shape}"
        use_dropout = self.uncond_prob > 0
        if (train and use_dropout) or (force_drop_ids is not None):
            caption = self.token_drop(caption, force_drop_ids, y_embedding)

        caption = self.y_proj(caption)

        return caption

# ---------------------------------------------------------------------------
# [upstream diffusion/model/nets/sana.py lines 235-241] — y_embedder build: uncond_prob=class_dropout_prob, token_num=model_max_length
# ---------------------------------------------------------------------------
        self.y_embedder = CaptionEmbedder(
            in_channels=caption_channels,
            hidden_size=hidden_size,
            uncond_prob=class_dropout_prob,
            act_layer=approx_gelu,
            token_num=model_max_length,
        )

# ---------------------------------------------------------------------------
# [upstream diffusion/model/nets/sana.py lines 396-410] — model init overwrites y_embedding with precomputed null embed
# ---------------------------------------------------------------------------
        # load null embed
        try:
            null_embed = torch.load(self.null_embed_path, map_location="cpu")
            self.y_embedder.y_embedding.data = null_embed["uncond_prompt_embeds"][0]
            if get_rank() == 0:
                self.logger(colored(f"Load null embed from {self.null_embed_path}....", "green"))
        except Exception as e:
            if get_rank() == 0:
                self.logger(
                    colored(
                        f"Failed to load null embed from {self.null_embed_path}....{e}. Ignore the error during inference",
                        "red",
                    )
                )


# ---------------------------------------------------------------------------
# [upstream diffusion/model/nets/sana_multi_scale_video.py lines 590-652] — SanaMSVideo.forward: timestep norm, x/y embed, mask int16 -> y_lens
# ---------------------------------------------------------------------------
    def forward(self, x, timestep, y, mask=None, **kwargs):
        """
        Forward pass of Sana.
        x: (N, C, T, H, W) tensor of spatial inputs (images or latent representations of images)
        t: (N,) tensor of diffusion timesteps or (N, 1, F) tensor of diffusion timesteps
        y: (N, 1, 120, C) tensor of class labels
        """
        bs = x.shape[0]
        x = x.to(self.dtype)
        if self.timestep_norm_scale_factor != 1.0:
            timestep = (timestep.float() / self.timestep_norm_scale_factor).to(torch.float32)
        else:
            timestep = timestep.long().to(torch.float32)
        y = y.to(self.dtype)
        self.f, self.h, self.w = (
            x.shape[-3] // self.patch_size[0],
            x.shape[-2] // self.patch_size[1],
            x.shape[-1] // self.patch_size[2],
        )

        data_info = kwargs.get("data_info", {})
        if data_info.get("image_vae_embeds", None) is not None:
            x = torch.cat([x, data_info["image_vae_embeds"].to(self.dtype)], dim=1)
        if data_info.get("image_embeds", None) is not None:
            image_embeds = data_info["image_embeds"].to(self.dtype)
            image_embeds = self.image_embedder(image_embeds)
            kwargs["image_embeds"] = image_embeds

        if self.pack_latents:
            x = self._pack_latents(x, bs, self.in_channels, self.h, self.w, self.f)
            self.h = self.h // 2
            self.w = self.w // 2
        if self.x_embedder.patch_size != self.x_embedder.kernel_size and self.x_embedder.kernel_size == (1, 2, 2):
            x = F.pad(x, (0, 1, 0, 1, 0, 0))

        x = self.x_embedder(x)
        image_pos_embed = None
        if self.use_pe:
            x, image_pos_embed = self._apply_positional_embedding(x, bs)

        t = self.t_embedder(timestep.flatten())  # (N, D)
        t0 = self.t_block(t)
        t = t.unflatten(dim=0, sizes=timestep.shape)
        t0 = t0.unflatten(dim=0, sizes=timestep.shape)
        y = self.y_embedder(y, self.training, mask=mask)  # (N, D)
        if self.y_norm:
            y = self.attention_y_norm(y)

        if mask is not None:
            mask = mask.to(torch.int16)
            mask = mask.repeat(y.shape[0] // mask.shape[0], 1) if mask.shape[0] != y.shape[0] else mask
            mask = mask.squeeze(1).squeeze(1)
            if _xformers_available:
                y = y.squeeze(1).masked_select(mask.unsqueeze(-1) != 0).view(1, -1, x.shape[-1])
                y_lens = mask.sum(dim=1).tolist()
            else:
                y_lens = mask
        elif _xformers_available:
            y_lens = [y.shape[2]] * y.shape[0]
            y = y.squeeze(1).view(1, -1, x.shape[-1])
        else:
            raise ValueError(f"Attention type is not available due to _xformers_available={_xformers_available}.")


# ---------------------------------------------------------------------------
# [upstream diffusion/data/datasets/video/sana_video_data.py lines 331-334] — SanaZipDataset.__getitem__: fps=16 normalization for unimatch score
# ---------------------------------------------------------------------------

        fps = 16
        unimatch_ratio = 16 / fps


# ---------------------------------------------------------------------------
# [upstream diffusion/data/datasets/video/sana_video_data.py lines 347-380] — SanaZipDataset.__getitem__: motion-score caption suffix injection + weighted caption-type sampling
# ---------------------------------------------------------------------------

        # motion score
        motion_suffix = ""
        for suffix, thres in self.motion_score_file_thres.items():
            if suffix != "_unimatch":
                continue
            data_filter_json_path = data["zip_file"].replace(".zip", f"{suffix}.json")
            if os.path.exists(data_filter_json_path):
                data_filter_json = SanaZipDataset.lru_json_load(data_filter_json_path)
                if self.key in data_filter_json:
                    data_filter_info = data_filter_json[self.key]
                    score_data = data_filter_info[next(iter(data_filter_info))]
                    if isinstance(score_data, int) or isinstance(score_data, float):
                        score = score_data
                    elif isinstance(score_data, list) and self.motion_score_cal_type == "average":
                        score = sum(score_data) / len(score_data)
                    elif isinstance(score_data, list) and self.motion_score_cal_type == "max":
                        score = max(score_data)
                    else:
                        raise ValueError(
                            f"Unknown score type: {type(score_data)}, {score_data} {self.motion_score_cal_type}"
                        )

                    motion_suffix = f" motion score: {int(score * unimatch_ratio)}."

        # caption selction
        caption_type = self.weighted_sample_caption_type(info)
        if caption_type is None:
            self.logger.warning(f"No available caption for data path: {data['zip_file']}")
            txt_fea = ""
            caption_type = "null"
        else:
            txt_fea = "" if info[caption_type] is None else info[caption_type]
        txt_fea = txt_fea + motion_suffix

