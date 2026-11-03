"""
Copyright [2022] Victor C Hall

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
import copy
import glob as _glob
import hashlib
import logging
import os
import statistics
import traceback
from collections import Counter

import math
import torch
from torch.utils.data import Dataset
from typing_extensions import Literal

from data.data_loader import DataLoaderMultiAspect
from data.image_train_item import ImageTrainItem, check_caption_json
from data.video_train_item import VideoTrainItem
import random
from torchvision import transforms
from plugins.plugins import PluginRunner
from utils import stage_dump
from utils.stage_dump import Stage

class EveryDreamBatch(Dataset):
    """
    data_loader: `DataLoaderMultiAspect` object
    debug_level: 0=none, 1=print drops due to unfilled batches on aspect ratio buckets, 2=debug info per image, 3=save crops to disk for inspection
    conditional_dropout: probability of dropping the caption for a given image
    crop_jitter: percent of maximum cropping for crop jitter (ex 0.02 is two percent)
    seed: random seed
    """
    def __init__(self,
                 data_loader: DataLoaderMultiAspect,
                 tokenizer,
                 debug_level=0,
                 conditional_dropout=0.02,
                 crop_jitter=0.02,
                 seed=555,
                 tokenizer_2=None,
                 teacher_tokenizer=None,
                 teacher_tokenizer_2=None,
                 shuffle_tags=False,
                 keep_tags=0,
                 normalize_image=True,
                 plugin_runner:PluginRunner=None,
                 rated_dataset=False,
                 rated_dataset_dropout_target=0.5,
                 name='train',
                 contrastive_loss_batch_ids=None,
                 mask_p=0,
                 invert_masks=False,
                 contrastive_learning_dropout_p=0,
                 cond_dropout_noise_p=0,
                 default_motion_score=30,
                 load_dpo_bad=False,
                 rotation_degrees=0.0,
                 ):

        if plugin_runner is None:
            print("EveryDreamBatch using empty PluginRunner")
            plugin_runner = PluginRunner()

        self.contrastive_loss_batch_ids = contrastive_loss_batch_ids or []
        self.default_motion_score = default_motion_score
        self.data_loader = data_loader
        self.text_encoder_name = ""
        self.cache_text_embeddings = False
        self.clean_stale_embeddings = False
        self.batch_size = data_loader.batch_size
        self.debug_level = debug_level
        self.conditional_dropout = conditional_dropout
        self.crop_jitter = crop_jitter
        self.unloaded_to_idx = 0
        self.tokenizer = tokenizer
        self.tokenizer_2 = tokenizer_2
        # Teacher tokenizers: only stored when distinct from student tokenizers.
        # Identical tokenizer → same token IDs, no need to re-tokenize.
        self.teacher_tokenizer = teacher_tokenizer if (teacher_tokenizer is not None and teacher_tokenizer is not tokenizer) else None
        self.teacher_tokenizer_2 = teacher_tokenizer_2 if (teacher_tokenizer_2 is not None and teacher_tokenizer_2 is not tokenizer_2) else None
        self.max_token_length = None
        self.shuffle_tags = shuffle_tags
        self.keep_tags = keep_tags
        self.normalize_image = normalize_image
        self.plugin_runner = plugin_runner
        self.seed = seed
        self.rated_dataset = rated_dataset
        self.rated_dataset_dropout_target = rated_dataset_dropout_target
        # First epoch always trains on all images
        self.image_train_items: list[ImageTrainItem] = []
        self.__update_image_train_items(1.0)
        self.name = name
        self.mask_p = mask_p
        self.invert_masks = invert_masks
        self.contrastive_learning_dropout_p = contrastive_learning_dropout_p
        self.cond_dropout_noise_p = cond_dropout_noise_p
        self.random_instance = random.Random(seed)
        self.load_dpo_bad = load_dpo_bad
        self.rotation_degrees = rotation_degrees

        num_images = len(self.image_train_items)
        logging.info(f" ** Dataset '{name}': {num_images / self.batch_size:.0f} batches, num_images: {num_images}, batch_size: {self.batch_size}")

        if self.tokenizer is None:
            logging.info(f" ** Dataset '{name}': No tokenizer provided! You will crash on training.")
        else:
            self.max_token_length = self.tokenizer.model_max_length

    @property
    def is_sdxl(self):
        return self.tokenizer_2 is not None

    def shuffle(self, epoch_n: int, max_epochs: int):
        self.seed += 1

        if self.rated_dataset:
            dropout_fraction = (max_epochs - (epoch_n * self.rated_dataset_dropout_target)) / max_epochs
        else:
            dropout_fraction = 1.0

        self.__update_image_train_items(dropout_fraction)

    def __len__(self):
        return len(self.image_train_items)

    def __getitem__(self, i):
        example = {}

        train_item: dict = self.get_image_for_trainer(self.image_train_items[i], self.debug_level, batch_index=i)
        example["pathname"] = train_item["pathname"]
        example["_encoder_id"] = self.text_encoder_name
        example["_cache_text_embeddings"] = self.cache_text_embeddings
        example["_clean_stale_embeddings"] = self.clean_stale_embeddings

        use_imagenet_norm_std = False # done in VAE encode
        if use_imagenet_norm_std:
            mean = [0.485, 0.456, 0.406]
            std = [0.229, 0.224, 0.225]
        else:
            mean = [0.5]
            std = [0.5]

        if self.normalize_image:
            image_transforms = transforms.Compose(
                [
                    transforms.ToTensor(),
                    transforms.Normalize(mean, std),
                ]
            )
        else:
            image_transforms = transforms.Compose(
                [
                    transforms.ToTensor(),
                ]
            )

        if (self.shuffle_tags or train_item["shuffle_tags"]) and not train_item["do_contrastive_learning"]:
            example["caption"] = train_item["caption"].get_shuffled_caption(self.seed, keep_tags=self.keep_tags)
        else:
            example["caption"] = train_item["caption"].get_caption()
        if train_item.get("is_video") and 'motion score:' not in example["caption"].lower():
            example["caption"] = _inject_motion_score(example["caption"], self.default_motion_score)
        check_caption_json(example["caption"])

        if self.random_instance.random() <= self.contrastive_learning_dropout_p:
            example["do_contrastive_learning"] = False

        if train_item["image"] is None:
            example["image"] = None
        else:
            if train_item.get("is_video"):
                frames_np = train_item["image"]
                frames_pt = torch.from_numpy(frames_np)
                if frames_pt.dtype == torch.uint8:
                    frames_pt = frames_pt.float() / 127.5 - 1.0
                else:
                    # harness official-parity frames (bd 2up.3): already float32
                    # [-1,1] in the official op order — re-normalizing would
                    # re-round and break bit-parity with the official runner.
                    frames_pt = frames_pt.float()
                frames_pt = frames_pt.permute(3, 0, 1, 2)
                stage_dump.dump_stage(frames_pt, Stage.FRAMES_NORMALIZED)
                example["image"] = frames_pt
            else:
                example["image"] = self.plugin_runner.run_transform_pil_image(train_item["image"])
                example["image"] = image_transforms(example["image"]) # range [-1, 1]
                stage_dump.dump_stage(example["image"], Stage.FRAMES_NORMALIZED)
        if train_item["mask"] is not None:
            mask_transforms = transforms.Compose(
                [
                    transforms.ToTensor()
                ]
            )
            example["mask"] = mask_transforms(train_item["mask"])
        else:
            example["mask"] = None
        if train_item.get("dpo_bad") is not None and not train_item.get("is_video"):
            example["dpo_bad"] = image_transforms(train_item["dpo_bad"])
        else:
            example["dpo_bad"] = None
        example["untransformed_caption"] = example["caption"]
        example["cond_dropout"] = train_item["cond_dropout"]
        example["caption"] = self.plugin_runner.run_transform_caption(example["caption"], pathname=example["pathname"])
        if type(example["caption"]) is dict:
            caption_dict = example["caption"]
        else:
            caption_dict = {"default": example["caption"]}

        try:
            caption_keys = list(caption_dict.keys())
            example["caption"] = {k: caption_dict.get(k, None) or caption_dict[self.random_instance.choice(caption_keys)]
                                  for k in caption_keys}
        except (ValueError, TypeError) as e:
            traceback.print_exc()
            print('caption_dict:', caption_dict)
            print('train_item:', train_item)
            raise

        example["add_time_ids"] = train_item["add_time_ids"]


        example["runt_size"] = train_item["runt_size"]

        additional_scale_factor = 1
        if train_item["do_contrastive_learning"]:
            additional_scale_factor = 1
        example["loss_scale"] = train_item["loss_scale"] * additional_scale_factor

        example["do_contrastive_learning"] = train_item["do_contrastive_learning"]
        example["timesteps_range"] = train_item["timesteps_range"]

        return example

    def get_image_for_trainer(self, image_train_item, debug_level=0, batch_index=0):
        example = {}
        save = debug_level > 2

        do_contrastive_learning = (image_train_item.batch_id in self.contrastive_loss_batch_ids)

        path_hash = int(hashlib.md5(image_train_item.pathname.encode()).hexdigest(), 16) & 0x7fffffff
        rng = random.Random(self.seed ^ path_hash ^ batch_index)

        # previous logic: if runt_size > 0, no crop jitter, else use self.crop_jitter
        # now, though, we always drop non-runts, so we can always use self.crop_jitter
        #crop_jitter = (0.0
        #               if image_train_item.runt_size > 0
        #               else self.crop_jitter)
        crop_jitter = self.crop_jitter

        is_video_item = getattr(image_train_item, 'is_video', False)
        if is_video_item:
            image_train_tmp, (crop_tl_x, crop_tl_y, uncropped_w, uncropped_h) = image_train_item.hydrate(
                save=save, crop_jitter=crop_jitter, load_mask=False, invert_mask=False,
                return_crop_info=True, rng=rng,
            )
            example["is_video"] = True
            example["image"] = image_train_tmp.frames.copy()
            image_train_tmp.frames = None
            example["mask"] = None
            example["dpo_bad"] = None
            example["caption"] = image_train_tmp.caption
            example["cond_dropout"] = image_train_tmp.cond_dropout
            example["runt_size"] = image_train_tmp.runt_size
            example["shuffle_tags"] = image_train_tmp.shuffle_tags
            example["loss_scale"] = image_train_tmp.loss_scale
            example["batch_id"] = image_train_tmp.batch_id
            example["do_contrastive_learning"] = do_contrastive_learning
            example["timesteps_range"] = image_train_tmp.timesteps_range
            example["pathname"] = image_train_tmp.pathname
            example["add_time_ids"] = _get_add_time_ids(
                original_size_hw=(uncropped_h, uncropped_w),
                target_size_hw=(image_train_item.target_wh[1], image_train_item.target_wh[0]),
                crops_coords_top_left=(crop_tl_y, crop_tl_x),
                dtype=torch.float32,
            )
            return example

        load_mask = (rng.random() < self.mask_p)
        image_train_tmp, (crop_tl_x, crop_tl_y, uncropped_w, uncropped_h) = image_train_item.hydrate(save=save, crop_jitter=crop_jitter, load_mask=load_mask, invert_mask=self.invert_masks, return_crop_info=True, rng=rng, load_dpo_bad=self.load_dpo_bad, rotation_degrees=self.rotation_degrees)
        example["image"] = None if image_train_tmp.image is None else image_train_tmp.image.copy() # hack to avoid memory leak
        example["mask"] = None if image_train_tmp.mask is None else image_train_tmp.mask.copy()    # hack to avoid memory leak
        example["dpo_bad"] = None if image_train_tmp.dpo_bad_image is None else image_train_tmp.dpo_bad_image.copy()
        image_train_tmp.image = None # hack to avoid memory leak
        image_train_tmp.mask = None  # hack to avoid memory leak
        image_train_tmp.dpo_bad_image = None
        example["caption"] = image_train_tmp.caption
        example["cond_dropout"] = image_train_tmp.cond_dropout
        example["runt_size"] = image_train_tmp.runt_size
        example["shuffle_tags"] = image_train_tmp.shuffle_tags
        example["loss_scale"] = image_train_tmp.loss_scale
        example["batch_id"] = image_train_tmp.batch_id
        example["do_contrastive_learning"] = do_contrastive_learning
        example["timesteps_range"] = image_train_tmp.timesteps_range
        example["pathname"] = image_train_tmp.pathname

        example["add_time_ids"] = _get_add_time_ids(
            original_size_hw = (uncropped_h, uncropped_w),
            target_size_hw = (image_train_item.target_wh[1], image_train_item.target_wh[0]),
            crops_coords_top_left = (crop_tl_y, crop_tl_x),
            dtype=torch.float32
        )

        return example

    def __update_image_train_items(self, dropout_fraction: float):
        self.image_train_items = self.data_loader.get_shuffled_image_buckets(dropout_fraction)


class DataLoaderWithFixedBuffer(torch.utils.data.DataLoader):
    def __init__(self, dataset, buffer_tensor, batch_size:int, max_pixels: int, buffer_dtype: torch.dtype, device="cuda"):
        color_channels = 3
        buffer_size = batch_size * color_channels * max_pixels
        self.buffer_size = buffer_size

        buffer_tensor = torch.empty(buffer_size, dtype=buffer_dtype, device=device).pin_memory()
        self.buffer_tensor = buffer_tensor
        logging.info(f"buffer_tensor created with shape: {buffer_tensor.shape}")

        super().__init__(dataset, batch_size=batch_size, shuffle=False, num_workers=min(batch_size, os.cpu_count()), collate_fn=self.fixed_collate_fn)

    def fixed_collate_fn(self, batch):
        """
        Collates images to a pinned buffer returned as a view using actual resolution shape
        """
        images = [example["image"] for example in batch]

        # map the image data to the fixed buffer view
        w, h = images[0].size
        for i in range(self.batch_size):
            image = batch["image"][i]
            self.buffer_tensor[i*self.buffer_size//self.batch_size:(i+1)*self.buffer_size//self.batch_size] = image.view(-1)
            images = self.buffer_tensor.view(self.batch_size, 3, w, h)

        captions = [example["caption"] for example in batch]
        runt_size = batch[0]["runt_size"]

        images = torch.stack(images)
        images = images.to(memory_format=torch.contiguous_format).float()

        ret = {
            "image": images,
            "captions": captions,
            "runt_size": runt_size,
        }

        del batch
        return ret


def build_torch_dataloader(dataset, batch_size, num_workers=None) -> torch.utils.data.DataLoader:
    num_workers = num_workers if num_workers is not None else min(batch_size, os.cpu_count())
    logging.info(f"* building torch DataLoader with num dataloader workers num_workers={num_workers}")
    dataloader = torch.utils.data.DataLoader(
        dataset,
        batch_size= batch_size,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=collate_fn,
        pin_memory=False
    )
    return dataloader


def _build_caption_counts_per_category(batch) -> Counter:
    return Counter([k
                    for b in batch
                    for k, v in b["caption"].items()])

def _replace_default_with_most_common(batch):
    caption_counts_per_category = _build_caption_counts_per_category(batch)
    # rename 'default' to the most common category
    for b in batch:
        if "default" in b["caption"]:
            replacement = next((k for k, _ in caption_counts_per_category.most_common()
                               if k != "default" and k not in b["caption"]), None)
            if replacement is not None:
                b["caption"][replacement] = b["caption"]["default"]
                del b["caption"]["default"]

def collapse_captions(batch):
    _replace_default_with_most_common(batch)
    caption_counts_per_category = _build_caption_counts_per_category(batch)
    assert len(caption_counts_per_category) > 0

    keys_in_count_order_desc = [k for k, _ in caption_counts_per_category.most_common()]
    #print("category counts:", caption_counts_per_category)
    keys_in_count_order_asc = list(reversed(keys_in_count_order_desc))

    #target_category_count = math.ceil(median(caption_counts_per_category.values()))
    #print(caption_counts_per_category, target_category_count)
    #target_category_count = 5
    caption_counts_per_example = [sum(1 for v in b["caption"].values()
                                     if v is not None and len(v.strip())>0)
                                  for b in batch]
    total_caption_counts = sum(caption_counts_per_example)
    target_category_count = math.ceil((statistics.median(caption_counts_per_example) + total_caption_counts/len(batch))/2)
    #print("counts:", caption_counts_per_example, ", target category count:", target_category_count)

    available_caption_categories_per_example = [
        {k for k, v in b["caption"].items()
         if v is not None}
        for b in batch
    ]
    for i, v in enumerate(available_caption_categories_per_example):
        v: set[str]
        if len(v) == 0:
            logging.warning(f"Warning: no captions at all for {batch[i]['pathname']} (not even emptystring). Inserting 'an image' as default caption")
            key = keys_in_count_order_desc[0]
            batch[i]["caption"][key] = "an image"
            available_caption_categories_per_example[i] = {key}

    remaining_captions = copy.deepcopy(available_caption_categories_per_example)

    caption_source_map = {}
    #print("keys in count order desc:", keys_in_count_order_desc)
    for category in keys_in_count_order_desc[:target_category_count]:
        caption_source_map[category] = {}
        for i, example in enumerate(batch):
            if category in remaining_captions[i]:
                caption_source_map[category][i] = category
                remaining_captions[i].remove(category)
            else:
                caption_source_map[category][i] = None

    # backfill Nones with remaining
    for category in keys_in_count_order_desc:
        if category not in caption_source_map:
            continue
        source_map = caption_source_map[category]
        for i in range(len(batch)):
            if source_map[i] is None:
                if not remaining_captions[i]:
                    # ran out of captions, refill
                    remaining_captions[i] = available_caption_categories_per_example[i].copy()
                    assert remaining_captions[i], f"example {i} has no available captions to refill from, this should not happen"
                if random.random() < 0.5:
                    # populate starting from least common captions
                    chosen = next(k for k in keys_in_count_order_asc
                              if k in remaining_captions[i])
                else:
                    # pick at random
                    chosen = random.choice(list(remaining_captions[i]))
                remaining_captions[i].remove(chosen)
                source_map[i] = chosen

    captions = {}
    # map from caption variant to source caption per example
    for k, source_map in caption_source_map.items():
        sourced_captions = [example["caption"].get(source_map.get(i, None), None)
                       for i, example in enumerate(batch)]
        if all(c is None for c in sourced_captions):
            continue
        captions[k] = sourced_captions

    return captions


def _cache_path_for(pathname: str, encoder_id: str, variant: str, caption_text: str) -> str:
    """Build the on-disk cache path for a single caption embedding."""
    import hashlib
    sha = hashlib.sha256(caption_text.encode("utf-8")).hexdigest()[:8]
    stem, _ = os.path.splitext(pathname)
    return f"{stem}.{encoder_id}.{variant}.{sha}.embeddings.safetensors"


def _load_precomputed_embeddings(
    pathnames: list[str],
    captions: dict[str, list[str]],
    encoder_id: str,
    device: torch.device,
    *,
    delete_stale: bool = False,
) -> dict[str, list[dict | None]]:
    """
    Load cached text embeddings for a batch.

    Returns a dict with the same keys as *captions*. Each value is a list (aligned
    with *pathnames*) containing either a dict with ``"embeds"`` (``(1, N, C)``)
    and ``"mask"`` (``(1, N)``) tensors, or ``None`` when no matching cache exists.

    Padding is applied per variant so all entries share the same ``N``.
    """
    if not encoder_id:
        return {k: [None] * len(v) for k, v in captions.items()}

    import safetensors.torch as _st

    result: dict[str, list[dict | None]] = {}

    for variant_key, caption_list in captions.items():
        entries: list[dict | None] = []

        for pathname, caption_text in zip(pathnames, caption_list):
            expected_hash = hashlib.sha256(caption_text.encode("utf-8")).hexdigest()[:8]
            stem, _ = os.path.splitext(pathname)
            pattern = f"{stem}.{encoder_id}.{variant_key}.*.embeddings.safetensors"
            hits = _glob.glob(pattern)

            loaded: dict | None = None
            stale_hits: list[str] = []

            for hit in hits:
                # extract hash segment (second-to-last dot-segment before extension)
                parts = os.path.basename(hit).split(".")
                # stem.encoder_id.variant.hash.embeddings.safetensors
                # -> ["stem", "encoder_id", "variant", "hash", "embeddings", "safetensors"]
                hit_hash = parts[-3] if len(parts) >= 4 else ""
                if hit_hash == expected_hash:
                    data = _st.load_file(hit, device=str(device))
                    loaded = {"embeds": data["embeds"], "mask": data["mask"]}
                    break
                else:
                    stale_hits.append(hit)

            if loaded is None:
                for stale in stale_hits:
                    logging.warning(
                        f"Stale embedding cache for {pathname}: "
                        f"expected hash {expected_hash}, found in {stale}. Recomputing."
                    )
                    if delete_stale:
                        os.remove(stale)
                entries.append(None)
            else:
                entries.append(loaded)

        # — pad to uniform N within this variant —
        nones = sum(1 for e in entries if e is None)
        if nones == 0 and entries:
            max_n = max(e["embeds"].shape[1] for e in entries)
            for e in entries:
                n = e["embeds"].shape[1]
                if n < max_n:
                    e["embeds"] = torch.nn.functional.pad(
                        e["embeds"], (0, 0, 0, max_n - n), value=0.0
                    )
                    e["mask"] = torch.nn.functional.pad(
                        e["mask"], (0, max_n - n), value=False
                    )

        result[variant_key] = entries

    return result


def collate_fn(batch):
    """
    Collates batches
    """
    batch_no_none = [e for e in batch if e["image"] is not None]
    dropped = len(batch) - len(batch_no_none)
    if dropped > 0:
        logging.warning(f"collate_fn: dropped {dropped} examples with None images")
        # duplicate last example to fill batch
        while len(batch_no_none) < len(batch) and batch_no_none:
            batch_no_none.append(batch_no_none[-1])
            batch[0]["runt_size"] += 1
        batch = batch_no_none

    images = [example["image"] for example in batch]
    masks = [example["mask"] for example in batch]
    pathnames = [example["pathname"] for example in batch]
    do_contrastive_learning = all(example["do_contrastive_learning"] for example in batch)

    # captions = [example["untransformed_caption" if do_contrastive_learning else "caption"] for example in batch]
    # replace all 'default' with the most common
    captions = collapse_captions(batch)

    if batch[0].get("_cache_text_embeddings", False):
        img_device = images[0].device if images else torch.device("cpu")
        encoder_id = batch[0].get("_encoder_id", "")
        precomputed = _load_precomputed_embeddings(
            pathnames, captions, encoder_id, img_device,
            delete_stale=batch[0].get("_clean_stale_embeddings", False),
        )
    else:
        precomputed = {k: [None] * len(v) for k, v in captions.items()}

    add_time_ids = torch.cat([example["add_time_ids"] for example in batch])

    runt_size = batch[0]["runt_size"]

    images = torch.stack(images)
    images = images.to(memory_format=torch.contiguous_format).float()

    if any(m is not None for m in masks):
        masks = [m if m is not None
                 else torch.ones([1, images[0].shape[1]//8, images[0].shape[2]//8], dtype=torch.float32).to(images.device)
                 for m in masks]
        masks = torch.stack(masks)
        assert masks.min() >= 0
        assert masks.max() <= 1
        masks = masks.to(memory_format=torch.contiguous_format).float()
    else:
        masks = None

    dpo_bads = [example.get("dpo_bad") for example in batch]
    if any(r is not None for r in dpo_bads):
        dpo_bads = [r if r is not None else torch.zeros_like(images[i])
                    for i, r in enumerate(dpo_bads)]
        dpo_bads = torch.stack(dpo_bads)
        dpo_bads = dpo_bads.to(memory_format=torch.contiguous_format).float()
    else:
        dpo_bads = None

    loss_scale = torch.tensor([example.get("loss_scale", 1) for example in batch])
    timesteps_range = [example["timesteps_range"] for example in batch]
    if all(tsr is None for tsr in timesteps_range):
        timesteps_range = None

    cond_dropout = [example.get("cond_dropout") for example in batch]

    ret = {
        "image": images,
        "mask": masks,
        "dpo_bad": dpo_bads,
        "captions": captions,
        "precomputed_embeddings": precomputed,
        "runt_size": runt_size,
        "loss_scale": loss_scale,
        "do_contrastive_learning": do_contrastive_learning,
        "timesteps_range": timesteps_range,
        "pathnames": pathnames,
        "cond_dropout": cond_dropout,
        "add_time_ids": add_time_ids,
    }

    del batch
    return ret



# from SDXLPipeline
def _get_add_time_ids(
        original_size_hw, crops_coords_top_left, target_size_hw, dtype
    ):
        """
        original_size_hw: (h, w) of the original image before resizing or cropping
        crops_coords_top_left: (y, x) of the top left corner of the crop in the original image coordinates (0, 0 if no cropping)
        target_size_hw: (h, w) of the final image fed to the model after cropping and resizing

        eg:
        """
        add_time_ids = list(original_size_hw + crops_coords_top_left + target_size_hw)

        passed_add_embed_dim = (
            256 #unet.config.addition_time_embed_dim
             * len(add_time_ids)
             + 1280 #text_encoder_projection_dim
        )
        expected_add_embed_dim = 2816 #unet.add_embedding.linear_1.in_features

        if expected_add_embed_dim != passed_add_embed_dim:
            raise ValueError(
                f"Model expects an added time embedding vector of length {expected_add_embed_dim}, but a vector of {passed_add_embed_dim} was created. The model has an incorrect config. Please check `unet.config.time_embedding_type` and `text_encoder_2.config.projection_dim`."
            )

        add_time_ids = torch.tensor([add_time_ids], dtype=dtype)
        return add_time_ids


def _inject_motion_score(str_caption: str, int_score: int) -> str:
    """
    Appends the motion score to a caption string as required by SANA-Video.
    Example: "A cat baking a cake." -> "A cat baking a cake. motion score: 30."
    """
    return f"{str_caption} motion score: {int_score}."
