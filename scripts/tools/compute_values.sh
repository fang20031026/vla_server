#!/bin/bash
# Compute per-frame value predictions and write them back to the dataset (key: value).
#
# Usage:
#   bash scripts/tools/compute_values.sh -c <path> --checkpoint_dir <dir> [-b N] [-w N]
#
# Options:
#   -c, --config          Config file path (required)
#       --checkpoint_dir  Checkpoint directory path (required)
#   -b, --batch_size      Batch size (default: 64)
#   -w, --num_workers     DataLoader workers (default: 32)
#
# Examples:
#   bash scripts/tools/compute_values.sh -c configs/train_ksy/pi06value_fold_clothes_1229.yaml --checkpoint_dir /path/to/checkpoint-40000
#   bash scripts/tools/compute_values.sh -c configs/train_ksy/pi06value_fold_clothes_1229.yaml --checkpoint_dir /path/to/checkpoint-40000 -b 64 -w 32

set -euo pipefail

export CUDA_VISIBLE_DEVICES=0

# Defaults
CONFIG_PATH=""
CHECKPOINT_DIR=""
BATCH_SIZE=64
NUM_WORKERS=32

# Parse named arguments
while [[ $# -gt 0 ]]; do
  case $1 in
    -c|--config)         CONFIG_PATH="$2"; shift 2 ;;
    --checkpoint_dir)    CHECKPOINT_DIR="$2"; shift 2 ;;
    -b|--batch_size)     BATCH_SIZE="$2"; shift 2 ;;
    -w|--num_workers)    NUM_WORKERS="$2"; shift 2 ;;
    *) echo "Unknown argument: $1" >&2; exit 1 ;;
  esac
done

[[ -z "$CONFIG_PATH" ]] && { echo "Error: --config is required" >&2; exit 1; }
[[ -z "$CHECKPOINT_DIR" ]] && { echo "Error: --checkpoint_dir is required" >&2; exit 1; }

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
cd "$REPO_ROOT"

source "$REPO_ROOT/scripts/common/conda.sh"
conda_activate_env

if [ ! -f "$CONFIG_PATH" ]; then
  echo "Config file not found: $CONFIG_PATH" >&2
  exit 1
fi

if [ ! -d "$CHECKPOINT_DIR" ]; then
  echo "Checkpoint dir not found: $CHECKPOINT_DIR" >&2
  exit 1
fi

echo "=========================================="
echo "Compute Values"
echo "=========================================="
echo "Config:          $CONFIG_PATH"
echo "checkpoint_dir:  $CHECKPOINT_DIR"
echo "batch_size:      $BATCH_SIZE"
echo "num_workers:     $NUM_WORKERS"
echo "=========================================="
echo ""

CMD=(python tools/pi06value/compute_values.py
  --checkpoint_dir "$CHECKPOINT_DIR"
  --config_path "$CONFIG_PATH"
  --batch_size "$BATCH_SIZE"
  --num_workers "$NUM_WORKERS"
)

"${CMD[@]}"
