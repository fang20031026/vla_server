#!/bin/bash
# Compute N-step advantages from saved per-frame values (no model inference).
#
# Usage:
#   bash scripts/tools/compute_advantages_fast.sh -c <path> [-n N] [-k KEY] [-o DIR]
#
# Options:
#   -c, --config      Config file path (required)
#   -n, --n_step      N-step value (default: 32)
#   -k, --value_key   Value key (default: value)
#   -o, --output_dir  Output directory
#
# Examples:
#   bash scripts/tools/compute_advantages_fast.sh -c configs/train_ksy/pi05_fold_clothes_300.yaml
#   bash scripts/tools/compute_advantages_fast.sh -c configs/train_ksy/pi05_fold_clothes_300.yaml -n 16

set -euo pipefail

export CUDA_VISIBLE_DEVICES=0

# Defaults
CONFIG_PATH=""
N_STEP=32
VALUE_KEY="value"
OUTPUT_DIR=""

# Parse named arguments
while [[ $# -gt 0 ]]; do
  case $1 in
    -c|--config)     CONFIG_PATH="$2"; shift 2 ;;
    -n|--n_step)     N_STEP="$2"; shift 2 ;;
    -k|--value_key)  VALUE_KEY="$2"; shift 2 ;;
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

CMD=(python tools/pi06value/compute_advantages_fast.py
  --config_path "$CONFIG_PATH"
  --n_step "$N_STEP"
  --value_key "$VALUE_KEY"
)

if [ -n "$OUTPUT_DIR" ]; then
  CMD+=(--output_dir "$OUTPUT_DIR")
fi

echo "=========================================="
echo "Compute Advantages"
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
