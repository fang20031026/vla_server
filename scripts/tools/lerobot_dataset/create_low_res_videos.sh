#!/bin/bash
# Create low-resolution video copies for faster data loading.
#
# Usage:
#   bash scripts/tools/lerobot_dataset/create_low_res_videos.sh -c <config_path> [options]
#
# Options:
#   -c, --config          Config file path (required)
#   -H, --height          Target height (default: 224)
#   -W, --width           Target width (default: 224)
#   -w, --workers         Parallel workers (default: auto)
#   -t, --ffmpeg_threads  Threads per ffmpeg process (default: 2)
#
# Example:
#   bash scripts/tools/lerobot_dataset/create_low_res_videos.sh -c configs/train_example/example_pi0.yaml

set -euo pipefail

# Configuration
CONFIG_PATH=""
HEIGHT=224
WIDTH=224
WORKERS=""
FFMPEG_THREADS=2

# Parse arguments
while [[ $# -gt 0 ]]; do
    case $1 in
        -c|--config)         CONFIG_PATH="$2"; shift 2 ;;
        -H|--height)         HEIGHT="$2"; shift 2 ;;
        -W|--width)          WIDTH="$2"; shift 2 ;;
        -w|--workers)        WORKERS="$2"; shift 2 ;;
        -t|--ffmpeg_threads) FFMPEG_THREADS="$2"; shift 2 ;;
        -h|--help)
            sed -n '2,13p' "$0" | sed 's/^# //'
            exit 0
            ;;
        *)
            echo "Unknown argument: $1" >&2
            exit 1
            ;;
    esac
done

# Validate required arguments
if [[ -z "$CONFIG_PATH" ]]; then
    echo "Error: --config is required" >&2
    exit 1
fi

# Check ffmpeg availability
if ! command -v ffmpeg >/dev/null 2>&1; then
    echo "Error: ffmpeg not found. Install with: apt install -y ffmpeg" >&2
    exit 1
fi

# Auto-detect workers if not specified
if [[ -z "$WORKERS" ]]; then
    CPU_COUNT=$(nproc 2>/dev/null || echo 8)
    WORKERS=$((CPU_COUNT / FFMPEG_THREADS))
    [[ $WORKERS -lt 1 ]] && WORKERS=1
fi

# Setup paths
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../../.." && pwd)"
cd "$REPO_ROOT"

# Activate conda environment
source "$REPO_ROOT/scripts/common/conda.sh"
conda_activate_env

# Validate config file
if [[ ! -f "$CONFIG_PATH" ]]; then
    echo "Config file not found: $CONFIG_PATH" >&2
    exit 1
fi

# Display configuration
echo "=========================================="
echo "Create Low-Res Videos"
echo "=========================================="
echo "Config:          $CONFIG_PATH"
echo "Resolution:      ${HEIGHT}x${WIDTH}"
echo "Workers:         $WORKERS"
echo "FFmpeg threads:  $FFMPEG_THREADS"
echo "=========================================="
echo ""

# Run the Python script
python tools/lerobot_dataset/create_low_res_videos.py \
    --config "$CONFIG_PATH" \
    --height "$HEIGHT" \
    --width "$WIDTH" \
    --workers "$WORKERS" \
    --ffmpeg_threads "$FFMPEG_THREADS"
