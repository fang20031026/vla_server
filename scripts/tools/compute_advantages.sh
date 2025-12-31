#!/bin/bash
# Compute N-step advantages by running a value model over the dataset.
#
# Usage:
#   bash scripts/tools/compute_advantages.sh -c <path> --checkpoint_dir <dir> [-n N] [-b N] [-w N]
#
# Options:
#   -c, --config          Config file path (required)
#       --checkpoint_dir  Checkpoint directory path (required)
#   -n, --n_step          N-step (default: 32)
#   -b, --batch_size      Batch size (default: 64)
#   -w, --num_workers     DataLoader workers (default: 32)
#
# Examples:
#   bash scripts/tools/compute_advantages.sh -c configs/train_ksy/pi06value_fold_clothes_1225.yaml --checkpoint_dir /path/to/checkpoint-30000
#   bash scripts/tools/compute_advantages.sh -c configs/train_ksy/pi06value_fold_clothes_1225.yaml --checkpoint_dir /path/to/checkpoint-30000 -n 16 -b 64 -w 32

set -euo pipefail

export CUDA_VISIBLE_DEVICES=0

# Defaults
CONFIG_PATH=""
CHECKPOINT_DIR=""
N_STEP=32
BATCH_SIZE=64
NUM_WORKERS=32

# Parse named arguments
while [[ $# -gt 0 ]]; do
  case $1 in
    -c|--config)         CONFIG_PATH="$2"; shift 2 ;;
    --checkpoint_dir)    CHECKPOINT_DIR="$2"; shift 2 ;;
    -n|--n_step)         N_STEP="$2"; shift 2 ;;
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

CMD=(python tools/pi06value/compute_advantages.py
  --checkpoint_dir "$CHECKPOINT_DIR"
  --config_path "$CONFIG_PATH"
  --n_step "$N_STEP"
  --batch_size "$BATCH_SIZE"
  --num_workers "$NUM_WORKERS"
)

echo "=========================================="
echo "Compute Advantages"
echo "=========================================="
echo "Config:          $CONFIG_PATH"
echo "checkpoint_dir:  $CHECKPOINT_DIR"
echo "n_step:          $N_STEP"
echo "batch_size:      $BATCH_SIZE"
echo "num_workers:     $NUM_WORKERS"
echo "=========================================="
echo ""

"${CMD[@]}"
