#!/bin/bash
# Visualize advantages from dataset and export videos.
#
# Usage:
#   bash scripts/tools/visualize_advantage.sh -c <path> [-o DIR] [-n N] [-f FPS] [-e IDS]
#
# Options:
#   -c, --config           Config file path (required)
#   -o, --output_dir       Output directory (optional)
#   -n, --num_trajectories Number of trajectories (default: 2)
#   -f, --fps              FPS (default: 10)
#   -e, --episode_indices  Comma-separated episode indices (optional, overrides num_trajectories)
#
# Examples:
#   bash scripts/tools/visualize_advantage.sh -c configs/train_ksy/pi06value_base.yaml
#   bash scripts/tools/visualize_advantage.sh -c configs/train_ksy/pi06value_base.yaml -o ./my_videos -n 10
#   bash scripts/tools/visualize_advantage.sh -c configs/train_ksy/pi06value_base.yaml -o ./my_videos -e 0,5,10,15

set -euo pipefail

export CUDA_VISIBLE_DEVICES=0

# Defaults
CONFIG_PATH=""
OUTPUT_DIR=""
NUM_TRAJECTORIES=2
FPS=10
EPISODE_INDICES=""

# Parse named arguments
while [[ $# -gt 0 ]]; do
  case $1 in
    -c|--config)           CONFIG_PATH="$2"; shift 2 ;;
    -o|--output_dir)       OUTPUT_DIR="$2"; shift 2 ;;
    -n|--num_trajectories) NUM_TRAJECTORIES="$2"; shift 2 ;;
    -f|--fps)              FPS="$2"; shift 2 ;;
    -e|--episode_indices)  EPISODE_INDICES="$2"; shift 2 ;;
    *) echo "Unknown argument: $1" >&2; exit 1 ;;
  esac
done

[[ -z "$CONFIG_PATH" ]] && { echo "Error: --config is required" >&2; exit 1; }

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
cd "$REPO_ROOT"

source "$REPO_ROOT/scripts/common/conda.sh"
conda_activate_env

if [ ! -f "$CONFIG_PATH" ]; then
  echo "Config file not found: $CONFIG_PATH" >&2
  exit 1
fi

CMD=(python tools/pi06value/visualize_advantages.py
  --config_path "$CONFIG_PATH"
  --fps "$FPS"
)

if [ -n "$OUTPUT_DIR" ]; then
  CMD+=(--output_dir "$OUTPUT_DIR")
fi

if [ -n "$EPISODE_INDICES" ]; then
  IFS=',' read -r -a EPISODES <<< "$EPISODE_INDICES"
  CMD+=(--episode_indices "${EPISODES[@]}")
  MODE_DESC="episode_indices: $EPISODE_INDICES"
else
  CMD+=(--num_trajectories "$NUM_TRAJECTORIES")
  MODE_DESC="num_trajectories: $NUM_TRAJECTORIES"
fi

echo "=========================================="
echo "Visualize Advantages"
echo "=========================================="
echo "Config:          $CONFIG_PATH"
if [ -n "$OUTPUT_DIR" ]; then
  echo "output_dir:      $OUTPUT_DIR"
else
  echo "output_dir:      (default: ./advantage_visualizations)"
fi
echo "Mode:            $MODE_DESC"
echo "fps:             $FPS"
echo "=========================================="
echo ""

"${CMD[@]}"
