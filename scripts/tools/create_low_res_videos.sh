#!/bin/bash
# Create low-resolution video copies for faster data loading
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

export HF_HOME=/kpfs-regular/xavier/.cache/huggingface
export https_proxy=http://10.5.0.191:6666

export CUDA_VISIBLE_DEVICES=0
export CUDA_HOME=/usr/local/cuda-12.4
export CONDA_PREFIX=/kpfs-regular/xavier/miniconda3/bin/activate
export CONDA_ENV=vla_new

apt install ffmpeg -y

source $CONDA_PREFIX
conda activate $CONDA_ENV

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
cd "$REPO_ROOT"

CONFIG_NAME="$1"
if [ -z "$CONFIG_NAME" ]; then
  echo "Error: config_name is required" >&2
  echo "Usage: bash $0 <config_name> [height] [width] [workers] [ffmpeg_threads]" >&2
  exit 1
fi

CONFIG_PATH="configs/train_ksy/${CONFIG_NAME}.yaml"
# CONFIG_PATH="configs/train_example/${CONFIG_NAME}.yaml"

if [ ! -f "$CONFIG_PATH" ]; then
  echo "配置文件不存在: $CONFIG_PATH" >&2
  exit 1
fi

# Default resolution is 224x224, can be overridden with arguments
HEIGHT="${2:-224}"
WIDTH="${3:-224}"

# Optional: Parallel workers (default: auto-detect)
WORKERS="${4:-32}"
# Optional: FFmpeg threads per worker (default: 2)
FFMPEG_THREADS="${5:-10}"

echo "Processing datasets from config: $CONFIG_PATH"
echo "Target resolution: ${HEIGHT}x${WIDTH}"
if [ -n "$WORKERS" ]; then
    echo "Parallel workers: $WORKERS"
fi
echo "FFmpeg threads per worker: $FFMPEG_THREADS"
echo ""

CMD="python tools/create_low_res_videos.py \
    --config=\"${CONFIG_PATH}\" \
    --height=\"${HEIGHT}\" \
    --width=\"${WIDTH}\" \
    --ffmpeg_threads=\"${FFMPEG_THREADS}\""

# Add workers parameter if specified
if [ -n "$WORKERS" ]; then
    CMD="$CMD --workers=\"${WORKERS}\""
fi

eval $CMD
