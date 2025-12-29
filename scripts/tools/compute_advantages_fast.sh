#!/bin/bash
# Compute N-step advantages from saved per-frame values (no model inference).
#
# Usage:
#   bash scripts/tools/compute_advantages_fast.sh <config_name> [n_step] [value_key] [output_dir]
#
# Examples:
#   # Default: n_step=32, value_key=value, save_statistics=true
#   bash scripts/tools/compute_advantages_fast.sh pi05_fold_clothes_300
#
#   # Custom settings
#   bash scripts/tools/compute_advantages_fast.sh pi05_fold_clothes_300 16 value /kpfs-regular/xavier/norm

set -euo pipefail

export CUDA_VISIBLE_DEVICES=0
export CUDA_HOME=/usr/local/cuda-12.4

CONFIG_NAME="${1:-}"
if [ -z "$CONFIG_NAME" ]; then
  echo "Usage: bash $0 <config_name> [n_step] [value_key] [output_dir]" >&2
  exit 1
fi

N_STEP="${2:-32}"
VALUE_KEY="${3:-value}"
OUTPUT_DIR="${4:-}"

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

CMD=(python tools/compute_advantages_fast.py
  --config_path "$CONFIG_PATH"
  --n_step "$N_STEP"
  --value_key "$VALUE_KEY"
)

if [ -n "$OUTPUT_DIR" ]; then
  CMD+=(--output_dir "$OUTPUT_DIR")
fi

echo "=========================================="
echo "Compute Advantages (Fast)"
echo "=========================================="
echo "Config:          $CONFIG_PATH"
echo "n_step:          $N_STEP"
echo "value_key:       $VALUE_KEY"
if [ -n "$OUTPUT_DIR" ]; then
  echo "output_dir:      $OUTPUT_DIR"
else
  echo "output_dir:      (from config normalization_base_path/<config_name>, if set)"
fi
echo "=========================================="
echo ""

"${CMD[@]}"
