#!/bin/bash
# Create low-resolution video copies for faster data loading.
#
# Usage:
#   bash scripts/tools/create_low_res_videos.sh <config_name> [height] [width] [workers] [ffmpeg_threads]
#
# Arguments:
#   config_name      : Name of config file in configs/train_ksy/ (required)
#   height           : Target height in pixels (default: 224)
#   width            : Target width in pixels (default: 224)
#   workers          : Number of parallel workers (default: auto-detect based on CPU)
#   ffmpeg_threads   : Number of threads per ffmpeg process (default: 2)
#
# Examples:
#   # Basic usage with defaults (224x224, auto workers, 2 threads/worker)
#   bash scripts/tools/create_low_res_videos.sh example_pi0
#
#   # Custom resolution
#   bash scripts/tools/create_low_res_videos.sh example_pi0 256 256
#
#   # Custom resolution and parallel settings
#   bash scripts/tools/create_low_res_videos.sh example_pi0 224 224 8 4
#   # This will use: 8 workers × 4 threads = 32 total threads

set -euo pipefail

export HF_HOME="${HF_HOME:-/kpfs-regular/xavier/.cache/huggingface}"
export https_proxy="${https_proxy:-http://10.5.0.191:6666}"

export CUDA_VISIBLE_DEVICES=0
export CUDA_HOME=/usr/local/cuda-12.4

CONFIG_NAME="${1:-}"
if [ -z "$CONFIG_NAME" ]; then
  echo "Usage: bash $0 <config_name> [height] [width] [workers] [ffmpeg_threads]" >&2
  exit 1
fi

HEIGHT="${2:-224}"
WIDTH="${3:-224}"
WORKERS="${4:-}"
FFMPEG_THREADS="${5:-2}"

ensure_ffmpeg() {
  if command -v ffmpeg >/dev/null 2>&1; then
    return 0
  fi

  echo "未找到 ffmpeg，尝试通过 apt 安装..." >&2

  local -a sudo_cmd=()
  if [ "${EUID:-$(id -u)}" -ne 0 ]; then
    if command -v sudo >/dev/null 2>&1; then
      sudo_cmd=(sudo)
    else
      echo "当前用户非 root 且未安装 sudo，无法自动安装 ffmpeg。" >&2
      return 1
    fi
  fi

  export DEBIAN_FRONTEND=noninteractive
  if command -v apt-get >/dev/null 2>&1; then
    "${sudo_cmd[@]}" apt-get update
    "${sudo_cmd[@]}" apt-get install -y ffmpeg
  elif command -v apt >/dev/null 2>&1; then
    "${sudo_cmd[@]}" apt update
    "${sudo_cmd[@]}" apt install -y ffmpeg
  else
    echo "未找到 apt/apt-get，无法自动安装 ffmpeg，请手动安装后重试。" >&2
    return 1
  fi

  if ! command -v ffmpeg >/dev/null 2>&1; then
    echo "自动安装 ffmpeg 失败，请手动安装后重试。" >&2
    return 1
  fi
}

ensure_ffmpeg

if [ -z "$WORKERS" ]; then
  if command -v nproc >/dev/null 2>&1; then
    CPU_COUNT="$(nproc)"
  else
    CPU_COUNT=8
  fi
  if [ "$FFMPEG_THREADS" -gt 0 ] 2>/dev/null; then
    WORKERS="$(( CPU_COUNT / FFMPEG_THREADS ))"
  else
    WORKERS="$CPU_COUNT"
  fi
  if [ "$WORKERS" -lt 1 ]; then
    WORKERS=1
  fi
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
cd "$REPO_ROOT"

source "$REPO_ROOT/scripts/common/conda.sh"
conda_activate_env

CONFIG_PATH="configs/train_ksy/${CONFIG_NAME}.yaml"
# CONFIG_PATH="configs/train_example/${CONFIG_NAME}.yaml"

if [ ! -f "$CONFIG_PATH" ]; then
  echo "配置文件不存在: $CONFIG_PATH" >&2
  exit 1
fi

CMD=(python tools/create_low_res_videos.py
  --config "$CONFIG_PATH"
  --height "$HEIGHT"
  --width "$WIDTH"
  --workers "$WORKERS"
  --ffmpeg_threads "$FFMPEG_THREADS"
)

echo "=========================================="
echo "Create Low-Res Videos"
echo "=========================================="
echo "Config:          $CONFIG_PATH"
echo "Resolution:      ${HEIGHT}x${WIDTH}"
echo "Workers:         $WORKERS"
echo "FFmpeg threads:  $FFMPEG_THREADS"
echo "=========================================="
echo ""

"${CMD[@]}"
