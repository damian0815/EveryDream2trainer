# Remote GPU wrapper — `scripts/remote_gpu.sh`

EveryDream2 training needs a CUDA device; local dev machines usually don't have
one. Cloud GPU boxes (vast.ai / runpod — see [CLOUD_SETUP.md](CLOUD_SETUP.md))
do, but their **host changes constantly**, so this wrapper never stores it:
pass `--host` on every invocation, or export `ED_GPU_HOST` for your session.
No hostname or IP belongs in the script, the repo, or an issue tracker.

## Quick start

```bash
# 0. If the provider gave you a "Master" socket instead of key+port:
#    (socket already established, e.g. by the vast.ai client)
bash scripts/remote_gpu.sh --sock /tmp/ed_gpu_ssh/ssh.sock --host root@<ip> check

# 1. Is the box healthy and are the SANA-Video weights cached?
bash scripts/remote_gpu.sh --host root@<ip>:<port> check

# 2. Which python will the box run? (System python — its image ships the CUDA stack.)
bash scripts/remote_gpu.sh --host root@<ip>:<port> find-python

# 3. Push local code changes to the remote checkout.
bash scripts/remote_gpu.sh --host root@<ip>:<port> --path /workspace/EveryDream2trainer up

# 4. Run anything in the remote checkout (system python; no venv activation).
bash scripts/remote_gpu.sh --host root@<ip>:<port> --path /workspace/EveryDream2trainer \
     run -- 'python train_sana.py --config train_sana_video.json'

# 5. Pull artifacts back BEFORE the box disappears.
bash scripts/remote_gpu.sh --host root@<ip>:<port> --path /workspace/EveryDream2trainer \
     down logs/sana_run1
# -> lands in ./remote_downloads/sana_run1
```

## Options

All options go **before** the subcommand.

| Option | Meaning |
|---|---|
| `--host <[user@]host[:port]>` | Required per invocation; falls back to `$ED_GPU_HOST`. A trailing `:port` is converted to `ssh -p`. |
| `--sock <path>` | Multiplex over an already-established ssh **Master socket** (`ssh -S <path> …`; vast.ai's "Master" connection), i.e. adds `-o ControlPath=<path>`. Falls back to `$ED_GPU_SSH_SOCK`. The `user@host` you pass must match the socket's master, or ssh falls back to a fresh direct connection. |
| `--path <dir>` | Remote repo directory; falls back to `$ED_GPU_REPO_PATH`. Needed by `run`, `up`, `down <relative>`. |
| `-i <key>` | SSH identity file. |
| `-p <port>` | SSH port (alternative to embedding it in `--host`). |
| `-o <opt=val>` | Extra raw ssh option, repeatable — e.g. `-o ProxyJump=user@jump.host` for boxes behind a jump server. |

## Subcommands

| Subcommand | What it does |
|---|---|
| `run -- <cmd>` | Executes `<cmd>` in the remote checkout with the box's system python (no venv activation). One quoted string is passed as a shell line (pipelines/redirects work); bare words are quoted individually. |
| `up` | `rsync -av --delete` of the local repo to the remote checkout, excluding heavy/machine-local paths (`.venv`, `chonkyfiles`, `*.safetensors`, `*.ckpt`, `logs/`, `outputs/`, `wandb/`, …). Creates the remote dir if missing. |
| `down <remote-path> [local-dest]` | `rsync` an artifact back. Relative remote paths resolve under `--path`; absolute paths are used as-is. Default destination `./remote_downloads/`. |
| `check` | Reports GPU model / driver / VRAM (`nvidia-smi`), `torch.__version__` + `torch.cuda.is_available()` from the box's python, and whether the SANA-Video and Gemma weights are in the HF cache. |
| `find-python` | Prints the box's resolved python (`which python`) — training runs use the system python, which ships the CUDA torch/diffusers stack. |

## Agent usage pattern

Later sessions should never ask "which host?" — the caller supplies it:

```bash
scripts/remote_gpu.sh --host "$SOME_HOST" --path "$SOME_DIR" run -- '<cmd>'
# then immediately, if the run produced artifacts:
scripts/remote_gpu.sh --host "$SOME_HOST" --path "$SOME_DIR" down <artifact-path>
```

## Ephemeral-host gotchas

1. **Host keys.** A fresh IP always triggers first-connection host-key
   acceptance, which would block an unattended run. The wrapper uses
   `-o StrictHostKeyChecking=accept-new`: new keys are recorded without a
   prompt, changed keys still refuse. Host checking is never disabled, and
   `BatchMode=yes` means the wrapper fails fast instead of hanging on a
   password prompt — key auth is required (on runpod: set `PUBLIC_KEY` in the
   pod config, per CLOUD_SETUP.md).
2. **Fresh box ≠ dev box.** A brand-new host has no cached model weights. Run
   `check` first; the first `run` that needs
   `Efficient-Large-Model/SANA-Video_2B_480p_diffusers` will download it into
   `~/.cache/huggingface` (or `$HF_HOME`) — expect many GB and minutes, which
   is why `check` verifies the cache.
3. **Python bootstrap (as of 2026-12-11).** Images vary: one box shipped the
   full CUDA diffusers stack in system python; a later one shipped **bare
   torch** (2.11.0+cu130) in a PEP-668 externally-managed environment whose
   `venv`/ensurepip is broken. The portable bootstrap is **uv**:

   ```bash
   curl -LsSf https://astral.sh/uv/install.sh | sh
   cd <remote repo> && uv sync                    # .venv from uv.lock
   uv pip install tensorboard pynvml ftfy         # not in the lock, needed by train_sana.py
   .venv/bin/python train_sana.py ...             # or PATH=<repo>/.venv/bin:$PATH
   ```

   `check`/`find-python` reflect the system python only; if they show torch but
   no diffusers, use the `.venv` above.
4. **Artifacts rot with the host.** The box can vanish between sessions.
   Anything you want to keep — logs, dumps, sample videos, checkpoints — must
   come down via `down` *before* the session ends. `remote_downloads/` is
   excluded from `up` so pulls don't bounce back.
5. **Slow local network, fast remote.** To download HuggingFace assets through
   the remote's connection, open a SOCKS proxy and point a *local* download
   through it:

   ```bash
   ssh -o StrictHostKeyChecking=accept-new -N -D 1080 user@host &
   export ALL_PROXY=socks5h://127.0.0.1:1080   # socks5h = resolve names remotely too
   hf download Efficient-Large-Model/SANA-Video_2B_480p_diffusers --local-dir models/sana-video
   ```

   (`huggingface_hub` rides on `requests`, which needs `PySocks` for socks
   URLs: `pip install "requests[socks]"` in the *local* environment.)
   The reverse direction works too: run the download remotely via `run --`
   with `HF_HOME` set, then `up`/`down` is unnecessary for weights at all.
6. **SSH config note.** Options passed to `rsync -e` are split on spaces, so
   key paths / usernames containing spaces aren't supported — put those in
   `~/.ssh/config` and pass `--host <alias>` instead.

## What this wrapper deliberately does NOT do

- Store or cache the hostname anywhere.
- Disable host-key verification.
- Sync weights, checkpoints, or venvs through git or `up` (too heavy — rely on
  the box's system python + HF cache, and `down` for artifacts).
