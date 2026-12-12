# AGENTS.md — EveryDream2trainer

## Remote GPU:

Do not download large model files here. Instead use the remote GPU at

`ssh -S /tmp/ed_gpu_ssh/ssh.sock -o BatchMode=yes root@121.123.61.16`

scripts/remote_gpu.sh has helpers.

## Entry points

| Script | Model type | Required arg |
|---|---|---|
| `train.py` | SD / SDXL | `--resume_ckpt` (path, HF repo ID, or `"findlast"`) |
| `train_diffusers.py` | Modern diffusers (`sana`, `sana-video`, `zimage`, `krea2`, …) | `--model_id` (HF repo ID or local dir); optional `--base` |
| `train_sana.py` | SANA (image + video) compatibility wrapper around `train_diffusers.py` | `--model_id` (HF hub); add `--is_video` for video |
| `evaluate_model.py` | Evaluation | — |
| `caption.py`, `caption_fl.py`, `caption_kosmos2.py` | Auto-captioning | — |
| `utils/sample_generator.py` | Standalone inference | `--resume_ckpt` or `--model_id` or `--config` |

## Config

- All args come from a JSON config (`--config train.json`). **CLI flags override JSON values.**
- Shared arg parser: `utils/train_args.py` → `build_argparser()` (used by `train.py`, `train_diffusers.py`, and `train_sana.py`).
- `train.py` default `--resume_ckpt` is `"sd_v1-5_vae.ckpt"`. Use `"findlast"` to resume the last checkpoint in `--logdir`.
- `train_diffusers.py` uses `--model_id` (auto-detecting the base via `model/bases.py::detect_base`, or explicit `--base`), supports QLoRA (`--lora --backbone_quantization {int4,int8,torchao_int8,torchao_fp8}`), inference quantization (`--te_quantization`), and frozen de-distillation adapters (`--training_adapter` + `--lora`, e.g. `train_zimage_turbo_qlora.json`).
- `train_sana.py` is a thin compatibility shim around `train_diffusers.py` preserving all `--sana_*` flags and s78 SANA-video parity defaults (see `train_sana_video.json`).

## Running

```bash
# Single GPU
python train.py --config train.json

# DDP (torchrun wrapper)
bash scripts/train_ddp.sh --nproc 2 --config train.json

# Modern diffusers (Z-Image-Turbo QLoRA + frozen training adapter)
python train_diffusers.py --config train_zimage_turbo_qlora.json

# SANA image (via train_diffusers.py or train_sana.py shim)
python train_sana.py --config train_flow_matching.json

# SANA video
python train_sana.py --config train_sana_video.json

# Standalone sample generation
python utils/sample_generator.py --resume_ckpt <path> --sample_prompts sample_prompts.json
```

## Testing

```bash
# Unit tests only (no GPU needed)
pytest test/ --maxfail=3 --disable-warnings -v

# Standalone test files (also no GPU)
pytest test_minsnrgamma.py --maxfail=3 --disable-warnings -v
pytest scripts/test_tokenizer.py --maxfail=3 --disable-warnings -v

# Integration tests (GPU required, opt-in)
ED_INTEGRATION_TESTS=1 pytest test/integration/ --maxfail=3 --disable-warnings -v
```

Tests use `unittest.TestCase`. Integration tests skip by default unless `ED_INTEGRATION_TESTS=1`.

## Architecture highlights

| Area | Key file | Role |
|---|---|---|
| Training driver | `core/step.py` → `run_accumulation_loop()` | Nibble-based OOM-robust accumulation, backward, optimizer step |
| Data pipeline | `data/every_dream.py` → `EveryDreamBatch` | Multi-aspect image loading, caption handling |
| Model loading (SD) | `model/training_model.py` | SD/SDXL model loading |
| Base registry | `model/bases.py` | Pure-Python `TrainBaseSpec` registry (`sana`, `sana-video`, `zimage`, `krea2`), `detect_base()`, `VALID_QUANT_MODES` |
| Model loading (Diffusers) | `model/diffusers_training_model.py` | Spec-driven `DiffusersTrainingModel`, QLoRA (`--backbone_quantization`), `--te_quantization`, `--training_adapter`, MLX-affine pre-quantized loader |
| Diffusers dispatch | `core/conditioning.py`, `core/latents.py`, `core/loss_diffusers.py` | Table-driven text conditioning, VAE latent normalization, and backbone forward/loss/DPO dispatch |
| Model loading (SANA) | `model/sana_training_model.py` | Thin compatibility wrapper around `diffusers_training_model.py` |
| Optimizers | `optimizer/optimizers.py` → `EveryDreamOptimizer` | AdamW, CAME, Prodigy, DAdapt, etc. |
| Plugins | `plugins/plugins.py` → `PluginRunner` | Hooks into training lifecycle |
| DDP | `utils/distributed.py` | Wrapper, sharding, barrier |
| Loss (SANA) | `core/loss_sana.py` | Flow-matching loss |
| SANA video debug map | `doc/SANA_VIDEO_DEBUG.md` | Pipeline map + known deviations vs official Sana `train_video_scripts` (corruption investigation) |
| QLoRA VRAM measurements | `doc/QLORA_VRAM.md` | Measured peak/reserved VRAM per quantization backend (bnb int4/int8, torchao int8/fp8, bf16) + `scripts/qlora_vram_probe.py` recipe |
| Self-flow | `core/self_flow.py` | Optional distillation-like loss (opt-in via `--self_flow_config`) |

## Key quirks

- **Nibble accumulation**: Batches split into micro-batches that fit VRAM. Single-image OOM retries once, then skips.
- **Multi-aspect bucketing**: Images grouped by aspect ratio. `target_wh` maps to closest bucket; undersized images flagged `is_undersized`.
- **Chaining**: `chain*.json` files run multiple training sessions sequentially with config overrides.
- **Semaphore files**: Create `WANT_SAMPLES_SEMAPHORE_FILE` to trigger mid-training sample generation.
- **SANA video**: `train_sana.py --is_video` with `data/video_train_item.py` handling. Known to corrupt over time — see `doc/SANA_VIDEO_DEBUG.md` for the pipeline map and ranked suspects.
- **SANA y_buffer cond dropout**: `--sana_cond_dropout y_buffer` switches cond dropout from ED's re-encoded-`""`/mask-zeroed drop to strict upstream `CaptionEmbedder.token_drop` parity — a trainable `sana_y_embedding` parameter on the backbone (seeded from the full-width `""` encode or restored from checkpoint/sidecar), attention mask untouched, exempt from `--unet_freeze_regex`, saved in full-FT state dicts and `sana_y_embedding.safetensors` for LoRA runs (`core/conditioning.py`). Default `reencode` preserves legacy behaviour.
- **SANA Gemma license**: Must accept at huggingface.co/google/gemma-2-2b-it and run `huggingface-cli login`.
- **Data resolvers**: `data_root` accepts folder path, JSON manifest path, or list of both.
- **Optimizer configs**: Drop-in `optimizer-*.json` files in repo root (e.g. `optimizer-adamw8bit.json`).
- **Validation**: Configured via `validation_config` JSON; supports held-out split.
- **Adding a new modern diffusers base**: Add one declarative `TrainBaseSpec` entry in `model/bases.py` (most-specific first), plus table entries in `core/conditioning.py`, `core/latents.py`, or `core/loss_diffusers.py` only if its API is non-standard. `test/test_diffusers_bases.py` automatically tests every registered spec.
- **Syncing to the box**: `scripts/remote_gpu.sh up` runs `rsync --delete`, which on a shared box checkout prunes remote-only artifacts (measured 2026-12-12: 358 files — `g12_*_samples/`, `dumps/`, `flowmatch-config/`). Prefer `rsync -rtlpc` with the same excludes and **no** `--delete`. A git worktree's `.git` is a *file*, so `/.git/`-style exclude patterns miss it — add `.git`; and since the remote checkout has no `.git` at all, record the local commit SHA with every sync.
- **Epoch-cadence saves**: `train_diffusers.py` honours `--save_every_n_epochs` only as of bd fmd (before the fix the predicate ran after `local_step += 1`, so it never fired and a diffusers LoRA run got just the end-of-training ckpt plus `--save_every` step saves — the completed lvs sweep has one `ckpts/` dir for 100 epochs). `--lora_save_every_n_epochs` is still read by `train.py` only (bd 7gt); with `--lora` the diffusers cadence saves are already rank-N adapters (~22 MB for SANA1.5 rank 16).
- **Manual GPU smoke-test recipe**: Use `scripts/remote_gpu.sh --sock <sock> --host <user@host> run -- '.venv/bin/python train_diffusers.py --config train_zimage_turbo_qlora.json --max_steps 1'` (supplying host/socket at runtime; verify `sana`, `sana-video`, and `zimage` QLoRA on real weights).
- **doc/ directory**: Extensive docs for tweaking, optimizers, data prep, etc.

## Lint & style

- pylint: `max-line-length=160` (`.pylintrc`).
- AGPL-3.0 licensed; CLA required for contributions (`doc/EveryDream_CLA.txt`).

## Environment

- **Terminal sandbox**: On this macOS host, `run_command` with `BypassSandbox: false` fails immediately with `sandbox-exec: sandbox_apply: Operation not permitted` (exit code 71) for all commands (`bd`, `git`, `pytest`, `ssh`, etc.). Always pass `BypassSandbox: true` on `run_command`.
- Python 3.1x required. Use `uv` for venv management.
- python libs are in `.venv/lib/python3.12/site-packages` (or `.venv/lib/python3.10/site-packages`).
- cuda and actual training GPU is not available in the current environment. For unit tests, mock GPU is used. For integration tests, a real GPU is required - direct user to run these if required. (***these instructions are incomplete - update them when you successfully run something***).
- Remote GPU box: use `scripts/remote_gpu.sh` with the host passed per invocation. Access may be via a pre-established ssh Master socket: `--sock /tmp/ed_gpu_ssh/ssh.sock --host root@<ip>` (vast.ai "Master" connection; `ED_GPU_SSH_SOCK` also works). Box images vary: one shipped the full CUDA stack in system python (verified 2026-11-02: torch 2.11.0+cu130, diffusers 0.42.0, bnb 0.50.2, av 19); a 2026-12-11 box shipped **bare torch** in a PEP-668 externally-managed env (broken ensurepip — `python -m venv` fails). Portable bootstrap is **uv**: install uv, `uv sync` in the remote checkout (torch 2.15.0/diffusers 0.42.1/transformers 5.22.1 per lock), then `uv pip install tensorboard pynvml ftfy` (not in the lock but imported by train_sana.py) and run via `.venv/bin/python`. The repo `.venv` is local-only and `up` excludes it (remote .venv is rsync-untouched). Verified working on the 2026-11-02 image: 1-step sana video capture `run -- 'python train_sana.py --config train_sana_video.json --model_id <local weights dir> ... --max_steps 1 --debug_dump_dir <dir>'` and the official-side harness runner `python debug/sana_ref/run_official_step.py`. Verified 2026-12-12 on the uv `.venv` box (torch 2.15.0+cu132, diffusers 0.42.1, transformers 5.22.1, bnb 0.50.2, torchao 0.18): `train_diffusers.py --config sana15-diffusers-cat-toy2-sweep.json` trains `SANA1.5_1.6B_1024px_diffusers` LoRA end-to-end off the HF cache with no download, ~2 s/step at batch 1 / 1024 px on a 16 GB RTX 5060 Ti including `te_quantization=int4` Gemma. That box's python has no `bc`, and its `date` is GNU while the mac's is BSD — write portable shell (`date -u +%Y-%m-%dT%H:%M:%SZ`, never `date -Is`). Three CPU tests fail on that box only (`test_find_last_checkpoint` x2 + prequant `torchao_int8` x1, tracked by bd EveryDream2trainer-2ha) while passing on macOS, so they are not a reason to block a sweep launch.
- The checked-in venv is partial: before `pytest test/` will pass, the missing deps must be installed with `uv pip install <pkg>` (observed missing: scipy, tensorboard, line_profiler, compel, peft, bitsandbytes, accelerate, omegaconf, torchsde, lpips, opencv-python, wandb, pynvml, ftfy, aiohttp, lion-pytorch, dowg, prodigyopt, pyyaml, attrs, pillow, av, typing_extensions). Unit tests pass on CPU; `test/test_data_resolver.py` needs those deps too.
- No CI test runner; two GH Actions workflows: `docker-image.yml` and `docker-publish.yml`.
- `resume_ckpt` HF model IDs cache to `~/.cache/huggingface`.

<!-- BEGIN BEADS INTEGRATION v:1 profile:full hash:bacef91e -->
## Issue Tracking with bd (beads)

**IMPORTANT**: This project uses **bd (beads)** for ALL issue tracking. Do NOT use markdown TODOs, task lists, or other tracking methods.

### Why bd?

- Dependency-aware: Track blockers and relationships between issues
- Git-friendly: Dolt-powered version control with native sync
- Agent-optimized: JSON output, ready work detection, discovered-from links
- Prevents duplicate tracking systems and confusion

### Quick Start

**Check for ready work:**

```bash
bd ready --json
```

**Create new issues:**

```bash
bd create "Issue title" --description="Detailed context" -t bug|feature|task -p 0-4 --json
bd create "Issue title" --description="What this issue is about" -p 1 --deps discovered-from:bd-123 --json
```

**Claim and update:**

```bash
bd update <id> --claim --json
bd update bd-42 --priority 1 --json
```

**Complete work:**

```bash
bd close bd-42 --reason "Completed" --json
```

### Issue Types

- `bug` - Something broken
- `feature` - New functionality
- `task` - Work item (tests, docs, refactoring)
- `epic` - Large feature with subtasks
- `chore` - Maintenance (dependencies, tooling)

### Priorities

- `0` - Critical (security, data loss, broken builds)
- `1` - High (major features, important bugs)
- `2` - Medium (default, nice-to-have)
- `3` - Low (polish, optimization)
- `4` - Backlog (future ideas)

### Workflow for AI Agents

1. **Check ready work**: `bd ready` shows unblocked issues
2. **Claim your task atomically**: `bd update <id> --claim`
3. **Work on it**: Implement, test, document
4. **Discover new work?** Create linked issue:
   - `bd create "Found bug" --description="Details about what was found" -p 1 --deps discovered-from:<parent-id>`
5. **Complete**: `bd close <id> --reason "Done"`

### Quality
- Use `--acceptance` and `--design` fields when creating issues
- Use `--validate` to check description completeness

### Lifecycle
- `bd defer <id>` / `bd supersede <id>` for issue management
- `bd stale` / `bd orphans` / `bd lint` for hygiene
- `bd human <id>` to flag for human decisions
- `bd formula list` / `bd mol pour <name>` for structured workflows

### Sync

bd stores issue history in Dolt:

- Each write auto-commits to Dolt history
- Use `bd dolt push`/`bd dolt pull` for remote sync
- Do not treat `.beads/issues.jsonl` as the sync protocol

**Architecture in one line:** issues live in a local Dolt DB; sync uses `refs/dolt/data` on your git remote; `.beads/issues.jsonl` is a passive export. See https://github.com/gastownhall/beads/blob/main/docs/core-concepts/sync-concepts.md for details and anti-patterns.

### Important Rules

- ✅ Use bd for ALL task tracking
- ✅ Always use `--json` flag for programmatic use
- ✅ Link discovered work with `discovered-from` dependencies
- ✅ Check `bd ready` before asking "what should I work on?"
- ❌ Do NOT create markdown TODO lists
- ❌ Do NOT use external issue trackers
- ❌ Do NOT duplicate tracking systems

For more details, see README.md and https://github.com/gastownhall/beads/blob/main/docs/getting-started/quickstart.md.

## Agent Context Profiles

The managed Beads block is task-tracking guidance, not permission to override repository, user, or orchestrator instructions.

- **Conservative (default)**: Use `bd` for task tracking. Do not run git commits, git pushes, or Dolt remote sync unless explicitly asked. At handoff, report changed files, validation, and suggested next commands.
- **Minimal**: Keep tool instruction files as pointers to `bd prime`; use the same conservative git policy unless active instructions say otherwise.
- **Team-maintainer**: Only when the repository explicitly opts in, agents may close beads, run quality gates, commit, and push as part of session close. A current "do not commit" or "do not push" instruction still wins.

## Session Completion

This protocol applies when ending a Beads implementation workflow. It is subordinate to explicit user, repository, and orchestrator instructions.

1. **File issues for remaining work** - Create beads for anything that needs follow-up
2. **Run quality gates** (if code changed) - Tests, linters, builds
3. **Update issue status** - Close finished work, update in-progress items
4. **Handle git/sync by active profile**:
   ```bash
   # Conservative/minimal/default: report status and proposed commands; wait for approval.
   git status

   # Team-maintainer opt-in only, unless current instructions forbid it:
   git pull --rebase
   bd dolt push
   git push
   git status
   ```
5. **Hand off** - Summarize changes, validation, issue status, and any blocked sync/commit/push step

**Critical rules:**
- Explicit user or orchestrator instructions override this Beads block.
- Do not commit or push without clear authority from the active profile or the current user request.
- If a required sync or push is blocked, stop and report the exact command and error.

<!-- END BEADS INTEGRATION -->

<!-- BEGIN BEADS CODEX SETUP: generated by bd setup codex -->
## Beads Issue Tracker

Use Beads (`bd`) for durable task tracking in repositories that include it. Use the `beads` skill at `.agents/skills/beads/SKILL.md` (project install) or `~/.agents/skills/beads/SKILL.md` (global install) for Beads workflow guidance, then use the `bd` CLI for issue operations.

### Quick Reference

```bash
bd ready                # Find available work
bd show <id>            # View issue details
bd update <id> --claim  # Claim work
bd close <id>           # Complete work
bd prime                # Refresh Beads context
```

### Rules

- Use `bd` for all task tracking; do not create markdown TODO lists.
- Run `bd prime` when Beads context is missing or stale. Codex 0.129.0+ can load Beads context automatically through native hooks; use `/hooks` to inspect or toggle them.
- Keep persistent project memory in Beads via `bd remember`; do not create ad hoc memory files.

**Architecture in one line:** issues live in a local Dolt DB; sync uses `refs/dolt/data` on your git remote; `.beads/issues.jsonl` is a passive export. See https://github.com/gastownhall/beads/blob/main/docs/core-concepts/sync-concepts.md for details and anti-patterns.
<!-- END BEADS CODEX SETUP -->
