#!/bin/bash
# Compute dataset normalization statistics (mean/std) defined by a training config.
#
# Usage:
#   bash scripts/tools/compute_norm_stats.sh <config_name>
#
# Example:
#   bash scripts/tools/compute_norm_stats.sh example_pi0

set -euo pipefail

export HF_HOME="${HF_HOME:-/kpfs-regular/xavier/.cache/huggingface}"
export https_proxy="${https_proxy:-http://10.5.0.191:6666}"

export CUDA_VISIBLE_DEVICES=0
export CUDA_HOME=/usr/local/cuda-12.4

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
cd "$REPO_ROOT"

CONFIG_NAME="${1:-}"
if [ -z "$CONFIG_NAME" ]; then
  echo "Usage: bash $0 <config_name>" >&2
  exit 1
fi

source "$REPO_ROOT/scripts/common/conda.sh"
conda_activate_env

CONFIG_PATH="configs/train_ksy/${CONFIG_NAME}.yaml"
# CONFIG_PATH="configs/train_example/${CONFIG_NAME}.yaml"

if [ ! -f "$CONFIG_PATH" ]; then
  echo "配置文件不存在: $CONFIG_PATH" >&2
  exit 1
fi

CMD=(python tools/compute_norm_stats.py
  --config_path "$CONFIG_PATH"
)

echo "=========================================="
echo "Compute Norm Stats"
echo "=========================================="
echo "Config:      $CONFIG_PATH"
echo "=========================================="
echo ""

"${CMD[@]}"
