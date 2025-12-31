#!/bin/bash
# Create low-resolution video copies for faster data loading.
#
# Usage:
#   bash scripts/tools/create_low_res_videos.sh -c <path> [-H N] [-W N] [--workers N] [--ffmpeg_threads N]
#
# Options:
#   -c, --config         Config file path (required)
#   -H, --height         Target height (default: 224)
#   -W, --width          Target width (default: 224)
#       --workers        Parallel workers (default: auto)
#       --ffmpeg_threads Threads per ffmpeg process (default: 2)
#
# Examples:
#   # Basic usage with defaults (224x224, auto workers, 2 threads/worker)
#   bash scripts/tools/create_low_res_videos.sh -c configs/train_ksy/example_pi0.yaml
#
#   # Custom resolution
#   bash scripts/tools/create_low_res_videos.sh -c configs/train_ksy/example_pi0.yaml -H 256 -W 256
#
#   # Custom resolution and parallel settings
#   bash scripts/tools/create_low_res_videos.sh -c configs/train_ksy/example_pi0.yaml --workers 8 --ffmpeg_threads 4
#   # This will use: 8 workers × 4 threads = 32 total threads

set -euo pipefail

export CUDA_VISIBLE_DEVICES=0

# Defaults
CONFIG_PATH=""
HEIGHT=224
WIDTH=224
WORKERS=""
FFMPEG_THREADS=2

# Parse named arguments
while [[ $# -gt 0 ]]; do
  case $1 in
    -c|--config)        CONFIG_PATH="$2"; shift 2 ;;
    -H|--height)        HEIGHT="$2"; shift 2 ;;
    -W|--width)         WIDTH="$2"; shift 2 ;;
    --workers)          WORKERS="$2"; shift 2 ;;
    --ffmpeg_threads)   FFMPEG_THREADS="$2"; shift 2 ;;
    *) echo "Unknown argument: $1" >&2; exit 1 ;;
  esac
done

[[ -z "$CONFIG_PATH" ]] && { echo "Error: --config is required" >&2; exit 1; }

if ! command -v ffmpeg >/dev/null 2>&1; then
  echo "Error: ffmpeg not found in PATH" >&2
  exit 1
fi

if [ -z "$WORKERS" ]; then
  CPU_COUNT="$(nproc 2>/dev/null || echo 8)"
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

if [ ! -f "$CONFIG_PATH" ]; then
  echo "Config file not found: $CONFIG_PATH" >&2
  exit 1
fi

CMD=(python tools/lerobot_dataset/create_low_res_videos.py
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
echo "workers:         $WORKERS"
echo "ffmpeg_threads:  $FFMPEG_THREADS"
echo "=========================================="
echo ""

"${CMD[@]}"
