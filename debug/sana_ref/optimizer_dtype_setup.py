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

# Comparison area 6: optimizer and dtype / mixed-precision setup.
# KEY FACTS:
#   * Video training runs FSDP by default (use_fsdp: true). set_fsdp_env():
#     FSDP_USE_ORIG_PARAMS=true + REDUCE_SCATTER/ALL_GATHER/OPTIMIZER_STATE
#     precision fp32, with Accelerator(mixed_precision="bf16"). Model built in
#     fp32; FSDP keeps fp32 original params (master weights), computes bf16.
#     -> official = fp32 master weights + fp32 optimizer states, bf16 compute.
#   * Optimizer: AdamW lr 5e-5 betas(0.9,0.999) eps 1e-10 wd 0 (yaml);
#     lr_schedule constant with 500-step warmup; gradient clip 0.1 via
#     accelerator.clip_grad_norm_ EVERY step when sync_gradients (train_step.py).
#   * No GradScaler for bf16; no DeepSpeed — accelerate handles it.
#   * EMA only in DDP mode (ema_update manual copy); FSDP mode warns and skips.
#   * Attention: fp32_attention: true in the video yaml (separate from FSDP cast).

# ---------------------------------------------------------------------------
# [upstream train_video_scripts/train_video_ivjoint.py lines 57-92] — set_fsdp_env (fp32 master/optimizer/comm precision) + ema_update
# ---------------------------------------------------------------------------
def set_fsdp_env():
    # Basic FSDP settings
    os.environ["ACCELERATE_USE_FSDP"] = "true"

    # Auto wrapping policy
    os.environ["FSDP_AUTO_WRAP_POLICY"] = "TRANSFORMER_BASED_WRAP"
    os.environ["FSDP_TRANSFORMER_CLS_TO_WRAP"] = "SanaVideoMSBlock"  # Your transformer block name

    # Performance optimization settings
    os.environ["FSDP_BACKWARD_PREFETCH"] = "BACKWARD_PRE"
    os.environ["FSDP_FORWARD_PREFETCH"] = "false"

    # State dict settings
    os.environ["FSDP_STATE_DICT_TYPE"] = "FULL_STATE_DICT"
    os.environ["FSDP_SYNC_MODULE_STATES"] = "true"
    os.environ["FSDP_USE_ORIG_PARAMS"] = "true"

    # Sharding strategy
    os.environ["FSDP_SHARDING_STRATEGY"] = "HYBRID_SHARD"  # FULL_SHARD

    # Memory optimization settings (optional)
    os.environ["FSDP_CPU_RAM_EFFICIENT_LOADING"] = "false"
    os.environ["FSDP_OFFLOAD_PARAMS"] = "false"

    # Precision settings
    os.environ["FSDP_REDUCE_SCATTER_PRECISION"] = "fp32"
    os.environ["FSDP_ALL_GATHER_PRECISION"] = "fp32"
    os.environ["FSDP_OPTIMIZER_STATE_PRECISION"] = "fp32"


def ema_update(model_dest, model_src, rate):
    param_dict_src = dict(model_src.named_parameters())
    for p_name, p_dest in model_dest.named_parameters():
        p_src = param_dict_src[p_name]
        assert p_src is not p_dest
        p_dest.data.mul_(rate).add_((1 - rate) * p_src.data)

# ---------------------------------------------------------------------------
# [upstream train_video_scripts/train_video_ivjoint.py lines 785-791] — Accelerator(mixed_precision=config.model.mixed_precision)
# ---------------------------------------------------------------------------
    accelerator = Accelerator(
        mixed_precision=config.model.mixed_precision,
        gradient_accumulation_steps=config.train.gradient_accumulation_steps,
        log_with=args.report_to,
        project_dir=osp.join(config.work_dir, "logs"),
        kwargs_handlers=[init_handler],
    )

# ---------------------------------------------------------------------------
# [upstream train_video_scripts/train_video_ivjoint.py lines 1141-1152] — build_model (fp32) + model_video_init_config
# ---------------------------------------------------------------------------
    # 5. build models
    os.environ["AUTOCAST_LINEAR_ATTN"] = "true" if config.model.autocast_linear_attn else "false"
    image_size = config.model.image_size
    latent_size = int(image_size) // config.vae.vae_stride[-1]
    model_kwargs = model_video_init_config(config, latent_size=latent_size)
    model = build_model(
        config.model.model,
        config.train.grad_checkpointing,
        getattr(config.model, "fp32_attention", False),
        null_embed_path=null_embed_path,
        **model_kwargs,
    ).train()

# ---------------------------------------------------------------------------
# [upstream train_video_scripts/train_video_ivjoint.py lines 1210-1225] — build_optimizer + build_lr_scheduler (constant + warmup)
# ---------------------------------------------------------------------------
    # 6. build optimizer and lr scheduler
    lr_scale_ratio = 1
    if getattr(config.train, "auto_lr", None):
        lr_scale_ratio = auto_scale_lr(
            config.train.train_batch_size * get_world_size() * config.train.gradient_accumulation_steps,
            config.train.optimizer,
            **config.train.auto_lr,
        )
    optimizer = build_optimizer(model, config.train.optimizer)

    if config.train.lr_schedule_args and config.train.lr_schedule_args.get("num_warmup_steps", None):
        config.train.lr_schedule_args["num_warmup_steps"] = (
            config.train.lr_schedule_args["num_warmup_steps"] * num_replicas
        )
    lr_scheduler = build_lr_scheduler(config.train, optimizer, train_dataloader, lr_scale_ratio)
    logger.warning(

# ---------------------------------------------------------------------------
# [upstream train_video_scripts/train_video_ivjoint.py lines 1322-1329] — accelerator.prepare(model/optimizer/lr_scheduler)
# ---------------------------------------------------------------------------
    # 8. Prepare everything
    # There is no specific order to remember, you just need to unpack the
    # objects in the same order you gave them to the prepare method.
    model = accelerator.prepare(model)
    if model_ema is not None and not config.train.use_fsdp:
        model_ema = accelerator.prepare(model_ema)
    optimizer, lr_scheduler = accelerator.prepare(optimizer, lr_scheduler)


# ---------------------------------------------------------------------------
# [upstream diffusion/utils/optimizer.py lines 139-188] — build_optimizer: mmcv paramwise (zero_weight_decay/lr_scale) -> AdamW
# ---------------------------------------------------------------------------
def build_optimizer(model, optimizer_cfg):
    # default parameter-wise config
    logger = get_root_logger()
    rank = int(os.environ["RANK"])
    if hasattr(model, "module"):
        model = model.module
    # set optimizer constructor
    optimizer_cfg.setdefault("constructor", "MyOptimizerConstructor")
    # parameter-wise setting: cancel weight decay for some specific modules
    custom_keys = dict()
    for name, module in model.named_modules():
        if hasattr(module, "zero_weight_decay"):
            custom_keys.update({f"{name}.{key}": dict(decay_mult=0) for key in module.zero_weight_decay})

        if hasattr(module, "lr_scale") and module.lr_scale is not None:
            for lr_mult, keys in module.lr_scale.items():
                custom_keys.update({f"{name}.{key}": dict(lr_mult=float(lr_mult)) for key in keys})

    paramwise_cfg = Config(dict(cfg=dict(custom_keys=custom_keys)))
    given_cfg = optimizer_cfg.get("paramwise_cfg")
    if given_cfg:
        paramwise_cfg.merge_from_dict(dict(cfg=given_cfg))
    optimizer_cfg["paramwise_cfg"] = paramwise_cfg.cfg
    # build optimizer
    optimizer = mm_build_optimizer(model, optimizer_cfg)

    weight_decay_groups = dict()
    lr_groups = dict()
    for group in optimizer.param_groups:
        if not group.get("requires_grad", True):
            continue
        lr_groups.setdefault(group["lr"], []).append(group)
        weight_decay_groups.setdefault(group["weight_decay"], []).append(group)

    learnable_count, fix_count = 0, 0
    for p in model.parameters():
        if p.requires_grad:
            learnable_count += 1
        else:
            fix_count += 1
    fix_info = colored(f"{learnable_count} are learnable, {fix_count} are fix", "green")
    lr_info = "Lr group: " + ", ".join([f"{len(group)} params with lr {lr:.5f}" for lr, group in lr_groups.items()])
    wd_info = "Weight decay group: " + ", ".join(
        [f"{len(group)} params with weight decay {wd}" for wd, group in weight_decay_groups.items()]
    )
    opt_info = f"{optimizer.__class__.__name__} Optimizer: total {len(optimizer.param_groups)} param groups, {fix_info}. {lr_info}; {wd_info}."
    if rank == 0:
        logger.info(opt_info)

    return optimizer

