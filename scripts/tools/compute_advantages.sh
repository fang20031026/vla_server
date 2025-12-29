#!/bin/bash
# Compute N-step advantages by running a value model over the dataset.
#
# Usage:
#   bash scripts/tools/compute_advantages.sh <config_name> [checkpoint_dir] [batch_size] [num_workers]
#
# Examples:
#   # Use default checkpoint_dir below
#   bash scripts/tools/compute_advantages.sh pi06value_fold_clothes_1225
#
#   # Specify checkpoint_dir explicitly
#   bash scripts/tools/compute_advantages.sh pi06value_fold_clothes_1225 /path/to/checkpoint-30000 64 32

set -euo pipefail

export CUDA_VISIBLE_DEVICES=0
export CUDA_HOME=/usr/local/cuda-12.4

# Default checkpoint location (edit these if needed)
BASE_DIR=/kpfs-regular/xavier/code/checkpoints/pi06_value
JOB_NAME=pi06value_fold_clothes_1225
MODEL_DIR=checkpoint-30000
DEFAULT_CHECKPOINT_DIR="${BASE_DIR}/${JOB_NAME}/${MODEL_DIR}"

CONFIG_NAME="${1:-}"
if [ -z "$CONFIG_NAME" ]; then
  echo "Usage: bash $0 <config_name> [checkpoint_dir] [batch_size] [num_workers]" >&2
  exit 1
fi

CHECKPOINT_DIR="${2:-$DEFAULT_CHECKPOINT_DIR}"
BATCH_SIZE="${3:-64}"
NUM_WORKERS="${4:-32}"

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

if [ ! -d "$CHECKPOINT_DIR" ]; then
  echo "Checkpoint 目录不存在: $CHECKPOINT_DIR" >&2
  exit 1
fi

CMD=(python tools/compute_advantages.py
  --checkpoint_dir "$CHECKPOINT_DIR"
  --config_path "$CONFIG_PATH"
  --batch_size "$BATCH_SIZE"
  --num_workers "$NUM_WORKERS"
)

echo "=========================================="
echo "Compute Advantages"
echo "=========================================="
echo "Config:      $CONFIG_PATH"
echo "Checkpoint:  $CHECKPOINT_DIR"
echo "Batch size:  $BATCH_SIZE"
echo "Num workers: $NUM_WORKERS"
echo "=========================================="
echo ""

"${CMD[@]}"
