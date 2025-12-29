#!/bin/bash
# Merge pre-computed advantages from datasets to generate statistics.
# This script reads advantage values from parquet files without recomputing them.
#
# Usage:
#   bash scripts/tools/merge_advantages.sh <config_name> [output_dir]
#
# Examples:
#   bash scripts/tools/merge_advantages.sh pi05_fold_clothes_300
#   bash scripts/tools/merge_advantages.sh pi05_fold_clothes_300 /kpfs-regular/xavier/norm/pi05_fold_clothes_1223_cfg_70

set -euo pipefail

export CUDA_VISIBLE_DEVICES=0
export CUDA_HOME=/usr/local/cuda-12.4

CONFIG_NAME="${1:-}"
if [ -z "$CONFIG_NAME" ]; then
  echo "Usage: bash $0 <config_name> [output_dir]" >&2
  exit 1
fi

OUTPUT_DIR="${2:-}"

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

CMD=(python tools/merge_advantages.py
  --config_path "$CONFIG_PATH"
)

if [ -n "$OUTPUT_DIR" ]; then
  CMD+=(--output_dir "$OUTPUT_DIR")
fi

echo "=========================================="
echo "Merge Advantages Statistics"
echo "=========================================="
echo "Config:          $CONFIG_PATH"
if [ -n "$OUTPUT_DIR" ]; then
  echo "Output dir:      $OUTPUT_DIR"
else
  echo "Output dir:      (from config normalization_base_path)"
fi
echo "=========================================="
echo ""

"${CMD[@]}"
