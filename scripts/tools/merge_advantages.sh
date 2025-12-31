#!/bin/bash
# Merge pre-computed advantages from datasets to generate statistics.
# This script reads advantage values from parquet files without recomputing them.
#
# Usage:
#   bash scripts/tools/merge_advantages.sh -c <path> [-o DIR]
#
# Options:
#   -c, --config      Config file path (required)
#   -o, --output_dir  Output directory (optional)
#
# Examples:
#   bash scripts/tools/merge_advantages.sh -c configs/train_ksy/pi05_fold_clothes_300.yaml
#   bash scripts/tools/merge_advantages.sh -c configs/train_ksy/pi05_fold_clothes_300.yaml -o /tmp/adv_stats

set -euo pipefail

export CUDA_VISIBLE_DEVICES=0

# Defaults
CONFIG_PATH=""
OUTPUT_DIR=""

# Parse named arguments
while [[ $# -gt 0 ]]; do
  case $1 in
    -c|--config)     CONFIG_PATH="$2"; shift 2 ;;
    -o|--output_dir) OUTPUT_DIR="$2"; shift 2 ;;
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

CMD=(python tools/pi06value/merge_advantages.py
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
  echo "output_dir:      $OUTPUT_DIR"
else
  echo "output_dir:      (from config normalization_base_path)"
fi
echo "=========================================="
echo ""

"${CMD[@]}"
