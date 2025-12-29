#!/bin/bash
# Visualize per-frame values stored in the dataset (key: value by default)
#
# Usage:
#   bash scripts/tools/visualize_value.sh <config_name> [output_dir] [num_trajectories] [fps]
#
# Examples:
#   bash scripts/tools/visualize_value.sh pi05_fold_clothes_300
#   bash scripts/tools/visualize_value.sh pi05_fold_clothes_300 /tmp/value_videos 2 30

set -euo pipefail

export CUDA_VISIBLE_DEVICES=0
export CUDA_HOME=/usr/local/cuda-12.4

CONFIG_NAME="${1:-}"
if [ -z "$CONFIG_NAME" ]; then
  echo "Usage: bash $0 <config_name> [output_dir] [num_trajectories] [fps]" >&2
  exit 1
fi

OUTPUT_DIR="${2:-/kpfs-regular/xavier/code/value_videos/${CONFIG_NAME}}"
NUM_TRAJECTORIES="${3:-2}"
FPS="${4:-30}"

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

echo "=========================================="
echo "Visualize Values"
echo "=========================================="
echo "Config:      $CONFIG_PATH"
echo "Output dir:  $OUTPUT_DIR"
echo "Trajectories:$NUM_TRAJECTORIES"
echo "FPS:         $FPS"
echo "=========================================="
echo ""

CMD=(python tools/visualize_value_predictions.py
  --config_path "$CONFIG_PATH"
  --output_dir "$OUTPUT_DIR"
  --num_trajectories "$NUM_TRAJECTORIES"
  --fps "$FPS"
)

"${CMD[@]}"

echo ""
echo "Done! Videos saved to ${OUTPUT_DIR}"
