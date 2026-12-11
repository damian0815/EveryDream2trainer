#!/usr/bin/env bash
# ---------------------------------------------------------------------------
# Convenience wrapper: run things on the (ephemeral) remote GPU box over
# ssh/rsync. The host changes constantly (vast.ai / runpod), so it is NEVER
# stored by this script — pass --host or set ED_GPU_HOST per invocation.
#
# Python: use the box's SYSTEM python (/usr/bin/python3 — its image ships the
# CUDA torch/diffusers stack). There is no venv bootstrap; `run` executes on
# the box's PATH as-is.
#
# Usage examples:
#   # What's on that box?
#   bash scripts/remote_gpu.sh --host root@my-gpu-box.example:22100 check
#
#   # Reuse an already-open "Master" socket (vast.ai style multiplexing) —
#   # the socket must already be established by the provider/`ssh -M`:
#   bash scripts/remote_gpu.sh --sock /tmp/ed_gpu_ssh/ssh.sock --host root@1.2.3.4 check
#
#   # Which python does the box resolve?
#   bash scripts/remote_gpu.sh --host root@my-gpu-box.example:22100 find-python
#
#   # Run a command in the remote repo checkout
#   bash scripts/remote_gpu.sh --host user@host --path /workspace/EveryDream2trainer \
#        run -- 'python train_sana.py --config train_sana_video.json'
#
#   # Push local code changes up / pull artifacts back down
#   bash scripts/remote_gpu.sh --host user@host --path /workspace/EveryDream2trainer up
#   bash scripts/remote_gpu.sh --host user@host down logs/sana_video_run1
#
# All options go BEFORE the subcommand:
#   --host <[user@]host[:port]>  required; falls back to $ED_GPU_HOST
#   --sock <path>                existing ssh Master socket to multiplex over
#                                (equivalent to `ssh -S <path>`); falls back to
#                                $ED_GPU_SSH_SOCK
#   --path <remote repo dir>     optional; falls back to $ED_GPU_REPO_PATH
#   -i <key>                     ssh identity file
#   -p <port>                    ssh port (alternative to host:port)
#   -o <opt=val>                 extra raw ssh option, repeatable
#                                (e.g. -o ProxyJump=user@jump.host)
#   -h | --help                  this message
#
# Subcommands:
#   run -- <cmd>         run <cmd> in the remote checkout (needs --path)
#   up                   rsync local repo code to the remote checkout (needs --path)
#   down <rpath> [lpath] rsync an artifact back; a relative rpath is resolved
#                        under --path, an absolute one is used as-is.
#                        lpath defaults to ./remote_downloads/
#   check                report GPU model, CUDA driver, torch.cuda.is_available(),
#                        and whether the SANA-Video weights are cached
#   find-python          print the box's resolved python ("which python")
#
# See doc/REMOTE_GPU.md for setup notes (keys, jump boxes, SOCKS proxy).
# ---------------------------------------------------------------------------
set -euo pipefail

# Repo dirs/files that must never go up (heavy, machine-local, or regenerated).
UP_EXCLUDES=(
  .git/ .venv/ venv/ __pycache__/ '*.pyc' chonkyfiles/ ckpt/ outputs/
  logs/ models/ wandb/ '*.ckpt' '*.safetensors' '*.gguf' '*.pt' remote_downloads/
)

usage() {
  cat <<'EOF'
Usage: scripts/remote_gpu.sh [options] <subcommand> [subcommand args]

Options (before the subcommand):
  --host <[user@]host[:port]>  Remote GPU host. Required; falls back to $ED_GPU_HOST.
  --sock <path>                Existing ssh Master socket to reuse (ssh -S).
                               Falls back to $ED_GPU_SSH_SOCK.
  --path <dir>                 Remote repo directory. Falls back to $ED_GPU_REPO_PATH.
  -i <key>                     SSH identity file.
  -p <port>                    SSH port (alternative to embedding :port in --host).
  -o <opt=val>                 Extra raw ssh option, repeatable (e.g. -o ProxyJump=user@jump).
  -h | --help                  This message.

Subcommands:
  run -- <cmd>         Run <cmd> in the remote checkout (needs --path).
  up                   rsync local code to the remote checkout (needs --path).
  down <rpath> [lpath] rsync an artifact back to local (default ./remote_downloads/).
  check                GPU model, CUDA driver, torch CUDA, cached SANA-Video weights.
  find-python          Print the box's resolved python ("which python").

Examples:
  scripts/remote_gpu.sh --host root@my-gpu-box.example:22100 check
  scripts/remote_gpu.sh --sock /tmp/ed_gpu_ssh/ssh.sock --host root@1.2.3.4 check
  ED_GPU_SSH_SOCK=/tmp/ed_gpu_ssh/ssh.sock ED_GPU_HOST=root@1.2.3.4 scripts/remote_gpu.sh check
  scripts/remote_gpu.sh --host root@my-gpu-box.example:22100 --path /workspace/EveryDream2trainer \
      run -- 'python train_sana.py --config train_sana_video.json'
  ED_GPU_HOST=user@host ED_GPU_REPO_PATH=/workspace/EveryDream2trainer \
      scripts/remote_gpu.sh up
EOF
  exit "${1:-0}"
}

HOST="${ED_GPU_HOST:-}"
REMOTE_PATH="${ED_GPU_REPO_PATH:-}"
SOCK="${ED_GPU_SSH_SOCK:-}"
SSH_ARGS=(-o StrictHostKeyChecking=accept-new -o BatchMode=yes)
SUBCOMMAND=""
SUBARGS=()

while [[ $# -gt 0 ]]; do
  case "$1" in
    --host)  HOST="$2"; shift 2 ;;
    --sock)  SOCK="$2"; shift 2 ;;
    --path)  REMOTE_PATH="$2"; shift 2 ;;
    -i)      SSH_ARGS+=(-i "$2"); shift 2 ;;
    -p)      SSH_ARGS+=(-p "$2"); shift 2 ;;
    -o)      SSH_ARGS+=(-o "$2"); shift 2 ;;
    -h|--help) usage ;;
    check|up|find-python)
      SUBCOMMAND="$1"; shift ;;
    run|down)
      SUBCOMMAND="$1"; shift
      if [[ "${1:-}" == "--" ]]; then shift; fi
      SUBARGS=("$@"); set -- ;;
    *)
      echo "Unknown argument: $1" >&2; usage 1 ;;
  esac
done

if [[ -z "$HOST" ]]; then
  echo "Error: no remote host. Pass --host <[user@]host[:port]> or set ED_GPU_HOST." >&2
  echo "(The GPU host is ephemeral and is never stored by this script.)" >&2
  exit 1
fi
if [[ -z "$SUBCOMMAND" ]]; then
  echo "Error: no subcommand given." >&2
  usage 1
fi

# Split a trailing :port off a scp-style "host:12345" argument.
if [[ "$HOST" =~ ^(.+):([0-9]+)$ ]]; then
  HOST="${BASH_REMATCH[1]}"
  SSH_ARGS+=(-p "${BASH_REMATCH[2]}")
fi

# Multiplex over an already-established ssh Master socket (vast.ai "Master"
# connections). Must match the master's user/host/port or ssh falls back to a
# fresh direct connection.
if [[ -n "$SOCK" ]]; then
  SSH_ARGS+=(-o "ControlPath=$SOCK")
fi

# rsync -e string: plain space-joined so rsync's word-split reassembles the
# same argv for ssh. (Tokens containing spaces are not supported; put such
# keys in an ssh config instead.)
RSYNC_SSH="ssh ${SSH_ARGS[*]}"

need_path() {
  if [[ -z "$REMOTE_PATH" ]]; then
    echo "Error: '$1' needs a remote repo dir. Pass --path <dir> or set ED_GPU_REPO_PATH." >&2
    exit 1
  fi
}

# Run argv on the host; stdin passes through untouched (used for `bash -s`).
remote() {
  ssh "${SSH_ARGS[@]}" -- "$HOST" "$@"
}

case "$SUBCOMMAND" in
  check)
    # Script goes to the remote over stdin (bash -s) so quoting stays simple;
    # \$-escaped variables expand remotely.
    remote bash -s <<EOF
set -euo pipefail
echo "== host: \$(hostname)"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader 2>/dev/null \
  || { echo 'nvidia-smi not found — not a GPU box?'; exit 1; }
PY="\$(command -v python || command -v python3 || true)"
if [ -n "\$PY" ]; then
  "\$PY" -c 'import torch; print("torch", torch.__version__, "cuda_available", torch.cuda.is_available())' \
    || echo 'torch import failed — system python missing torch?'
else
  echo 'no python on PATH'
fi
CACHE="\${HF_HOME:-\$HOME/.cache/huggingface}/hub"
for model in models--Efficient-Large-Model--SANA-Video_2B_480p_diffusers \\
             models--Efficient-Large-Model--gemma-2-2b-it \\
             models--google--gemma-2-2b-it; do
  if [ -d "\$CACHE/\$model" ]; then
    echo "weights cached: \$model (\$(du -sh "\$CACHE/\$model" 2>/dev/null | cut -f1))"
  else
    echo "weights MISSING: \$model"
  fi
done
EOF
    ;;

  find-python)
    remote which python
    ;;

  up)
    need_path up
    EXCLUDE_ARGS=()
    for pattern in "${UP_EXCLUDES[@]}"; do EXCLUDE_ARGS+=(--exclude "$pattern"); done
    # Ensure the remote dir exists (rsync otherwise dies on a fresh host).
    ssh "${SSH_ARGS[@]}" -- "$HOST" "mkdir -p '${REMOTE_PATH}'"
    rsync -av --delete "${EXCLUDE_ARGS[@]}" -e "$RSYNC_SSH" ./ "${HOST}:${REMOTE_PATH}/"
    ;;

  down)
    if [[ ${#SUBARGS[@]} -lt 1 ]]; then
      echo "Error: down needs a remote path: down <remote-repo-relative-or-absolute-path> [local-dest]" >&2
      usage 1
    fi
    SRC_PATH="${SUBARGS[0]}"
    DEST="${SUBARGS[1]:-remote_downloads}"
    if [[ "$SRC_PATH" != /* ]]; then
      need_path down
      SRC_PATH="${REMOTE_PATH}/${SRC_PATH}"
    fi
    mkdir -p "$DEST"
    # Trailing slash on file sources breaks rsync --safe-links semantics only
    # for dirs; pass through as given. Keep remote mtime for later diffing.
    rsync -av --safe-links -e "$RSYNC_SSH" "${HOST}:${SRC_PATH}" "${DEST}/"
    echo "Pulled ${SRC_PATH} -> ${DEST}/"
    echo "NOTE: the remote host is ephemeral — this local copy is now the durable one."
    ;;

  run)
    need_path run
    if [[ ${#SUBARGS[@]} -lt 1 ]]; then
      echo "Error: run needs a command: run -- '<cmd>'" >&2
      usage 1
    fi
    if [[ ${#SUBARGS[@]} -eq 1 ]]; then
      # One string: treat as a remote shell command line (lets users quote
      # whole pipelines like 'train.py ... | tee log').
      CMD="${SUBARGS[0]}"
    else
      # Many words: quote each so remote bash re-tokenizes them faithfully.
      printf -v CMD '%q ' "${SUBARGS[@]}"
      CMD="${CMD% }"
    fi
    # shellcheck disable=SC2029  # intentional local expansion of REMOTE_PATH
    remote "cd '${REMOTE_PATH}' && { ${CMD}; }"
    ;;
esac
