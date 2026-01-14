#!/bin/bash
# Compute per-frame rewards and write them back to the dataset (key: reward).
#
# Usage:
#   bash scripts/tools/qwen3adv/compute_rewards.sh -c <path> [--use_fine_task]
#
# Options:
#   -c, --config          Config file path (required)
#   --use_fine_task       Use fine task mode (default: coarse task)
#
# Example:
#   bash scripts/tools/qwen3adv/compute_rewards.sh -c configs/train_example/example_qwen3adv.yaml
#   bash scripts/tools/qwen3adv/compute_rewards.sh -c configs/train_example/example_qwen3adv.yaml --use_fine_task

set -euo pipefail

# Defaults
CONFIG_PATH=""
USE_COARSE_TASK="true"

# Parse named arguments
while [[ $# -gt 0 ]]; do
  case $1 in
    -c|--config)       CONFIG_PATH="$2"; shift 2 ;;
    --use_fine_task)   USE_COARSE_TASK="false"; shift ;;
    *) echo "Unknown argument: $1" >&2; exit 1 ;;
  esac
done

[[ -z "$CONFIG_PATH" ]] && { echo "Error: --config is required" >&2; exit 1; }

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../../.." && pwd)"
cd "$REPO_ROOT"

source "$REPO_ROOT/scripts/common/conda.sh"
conda_activate_env

if [ ! -f "$CONFIG_PATH" ]; then
  echo "Config file not found: $CONFIG_PATH" >&2
  exit 1
fi

echo "=========================================="
echo "Compute Rewards"
echo "=========================================="
echo "Config:          $CONFIG_PATH"
echo "use_coarse_task: $USE_COARSE_TASK"
echo "=========================================="
echo ""

if [ "$USE_COARSE_TASK" = "true" ]; then
  CMD=(python tools/qwen3adv/compute_rewards.py
    --config_path "$CONFIG_PATH"
    --use_coarse_task
  )
else
  CMD=(python tools/qwen3adv/compute_rewards.py
    --config_path "$CONFIG_PATH"
    --no-use_coarse_task
  )
fi

"${CMD[@]}"
