#!/usr/bin/env bash
set -euo pipefail

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda-12.4}"
export CONDA_ENV="${CONDA_ENV:-lingbotvla}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
VENDOR_ROOT="${VENDOR_ROOT:-$REPO_ROOT/third_parts/lingbot_vla_v2}"

source "$REPO_ROOT/scripts/common/conda.sh"
conda_activate_env

# CHECKPOINT_DIR="${CHECKPOINT_DIR:-/mnt/nfs_share/temp-data/frank_data/ckpt/lingbot-vla/s1_stationary_head_badlabels_20260813_inference/s1_stationary_head_badlabels_20260813/checkpoints/global_step_60000/hf_ckpt}"
CHECKPOINT_DIR="${CHECKPOINT_DIR:-/mnt/nfs_share/temp-data/frank_data/ckpt/lingbot-vla/s1_stationary_stereo_inference/s1_stationary_stereo/checkpoints/global_step_60000/hf_ckpt}"
# ROBO_NAME="${ROBO_NAME:-s1_stationary_head}"
ROBO_NAME="${ROBO_NAME:-s1_stationary_stereo}"
NORM_PATH="${NORM_PATH:-}"
HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-8000}"
USE_LENGTH="${USE_LENGTH:-25}"
USE_COMPILE="${USE_COMPILE:-0}"
PRESERVE_HEAD_FROM_STATE="${PRESERVE_HEAD_FROM_STATE:-0}"

if [[ ! -d "$VENDOR_ROOT" ]]; then
    echo "LingBotVLA vendor root not found: $VENDOR_ROOT" >&2
    exit 1
fi

if [[ ! -d "$CHECKPOINT_DIR" ]]; then
    echo "Checkpoint directory not found: $CHECKPOINT_DIR" >&2
    exit 1
fi

PYTHONPATH="$VENDOR_ROOT:$REPO_ROOT:${PYTHONPATH:-}" python - <<'PY'
import importlib.util
import sys

missing = []
for module in ("transformers.models.qwen3_vl", "safetensors", "websockets", "scipy"):
    if importlib.util.find_spec(module) is None:
        missing.append(module)

if missing:
    print(
        "LingBotVLA environment is missing required modules: "
        + ", ".join(missing),
        file=sys.stderr,
    )
    print(
        "Use a separate env matching third_parts/lingbot_vla_v2/requirements.txt "
        "(not the existing robot_learning env), for example CONDA_ENV=lingbotvla.",
        file=sys.stderr,
    )
    raise SystemExit(1)
PY

args=(
    --model_path "$CHECKPOINT_DIR"
    --robo_name "$ROBO_NAME"
    --host "$HOST"
    --port "$PORT"
    --use_length "$USE_LENGTH"
)

if [[ -n "$NORM_PATH" ]]; then
    args+=(--norm_path "$NORM_PATH")
fi

if [[ "$USE_COMPILE" != "0" && "$USE_COMPILE" != "false" && "$USE_COMPILE" != "False" ]]; then
    args+=(--use_compile)
fi

if [[ "$PRESERVE_HEAD_FROM_STATE" != "0" && "$PRESERVE_HEAD_FROM_STATE" != "false" && "$PRESERVE_HEAD_FROM_STATE" != "False" ]]; then
    args+=(--preserve_head_from_state)
fi

echo "Starting LingBotVLA S1 server"
echo "  checkpoint: $CHECKPOINT_DIR"
echo "  robo_name:  $ROBO_NAME"
echo "  listen:     ws://$HOST:$PORT"

cd "$VENDOR_ROOT"
PYTHONPATH="$VENDOR_ROOT:$REPO_ROOT:${PYTHONPATH:-}" python -m deploy.s1_websocket_server "${args[@]}"
