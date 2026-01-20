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
#   bash scripts/tools/lerobot_dataset/create_low_res_videos.sh -c configs/train/example_pi0.yaml

set -euo pipefail

CONFIG_PATH=""
HEIGHT=224
WIDTH=224
WORKERS=""
FFMPEG_THREADS=2

while [[ $# -gt 0 ]]; do
  case $1 in
    -c|--config)         CONFIG_PATH="$2"; shift 2 ;;
    -H|--height)         HEIGHT="$2"; shift 2 ;;
    -W|--width)          WIDTH="$2"; shift 2 ;;
    -w|--workers)        WORKERS="$2"; shift 2 ;;
    -t|--ffmpeg_threads) FFMPEG_THREADS="$2"; shift 2 ;;
    -h|--help)           sed -n '2,13p' "$0" | sed 's/^# //'; exit 0 ;;
    *) echo "Unknown argument: $1" >&2; exit 1 ;;
  esac
done

source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
setup_paths
activate_conda

require_var "config" "$CONFIG_PATH"
require_file "$CONFIG_PATH" "Config file"
command -v ffmpeg >/dev/null 2>&1 || { echo "Error: ffmpeg not found. Install with: apt install -y ffmpeg" >&2; exit 1; }

# Auto-detect workers if not specified
if [[ -z "$WORKERS" ]]; then
  CPU_COUNT=$(nproc 2>/dev/null || echo 8)
  WORKERS=$((CPU_COUNT / FFMPEG_THREADS))
  [[ $WORKERS -lt 1 ]] && WORKERS=1
fi

log_header "Create Low-Res Videos"
log_kv "Config" "$CONFIG_PATH"
log_kv "Resolution" "${HEIGHT}x${WIDTH}"
log_kv "Workers" "$WORKERS"
log_kv "FFmpeg threads" "$FFMPEG_THREADS"
log_separator
echo ""

exec python tools/lerobot_dataset/create_low_res_videos.py \
  --config "$CONFIG_PATH" \
  --height "$HEIGHT" \
  --width "$WIDTH" \
  --workers "$WORKERS" \
  --ffmpeg_threads "$FFMPEG_THREADS"
