#!/bin/bash
# Visualize advantages from dataset and export videos.
#
# Usage:
#   bash scripts/tools/visualize_advantage.sh <config_name> [output_dir] [num_trajectories] [episode_indices...]
#
# Examples:
#   bash scripts/tools/visualize_advantage.sh pi06value_base
#   bash scripts/tools/visualize_advantage.sh pi06value_base ./my_videos
#   bash scripts/tools/visualize_advantage.sh pi06value_base ./my_videos 10
#   bash scripts/tools/visualize_advantage.sh pi06value_base ./my_videos 0 0 5 10 15

set -euo pipefail

export CUDA_VISIBLE_DEVICES=0
export CUDA_HOME=/usr/local/cuda-12.4

CONFIG_NAME="${1:-}"
if [ -z "$CONFIG_NAME" ]; then
  echo "Usage: bash $0 <config_name> [output_dir] [num_trajectories] [episode_indices...]" >&2
  exit 1
fi

OUTPUT_DIR="${2:-/kpfs-regular/xavier/code/advantage_videos/${CONFIG_NAME}}"
NUM_TRAJECTORIES="${3:-2}"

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

CMD=(python tools/visualize_advantages.py
  --config_path "$CONFIG_PATH"
  --output_dir "$OUTPUT_DIR"
  --fps 10
)

if [ "$#" -gt 3 ]; then
  shift 3
  EPISODE_INDICES=("$@")
  CMD+=(--episode_indices "${EPISODE_INDICES[@]}")
  MODE_DESC="episodes: ${EPISODE_INDICES[*]}"
else
  CMD+=(--num_trajectories "$NUM_TRAJECTORIES")
  MODE_DESC="num_trajectories: $NUM_TRAJECTORIES"
fi

echo "=========================================="
echo "Visualize Advantages"
echo "=========================================="
echo "Config:          $CONFIG_PATH"
echo "Output dir:      $OUTPUT_DIR"
echo "Mode:            $MODE_DESC"
echo "FPS:             10"
echo "=========================================="
echo ""

"${CMD[@]}"

echo ""
echo "Done! Videos saved to ${OUTPUT_DIR}"
