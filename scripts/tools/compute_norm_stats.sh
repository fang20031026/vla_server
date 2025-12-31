#!/bin/bash
# Compute dataset normalization statistics (mean/std) defined by a training config.
#
# Usage:
#   bash scripts/tools/compute_norm_stats.sh -c <path>
#
# Options:
#   -c, --config  Config file path (required)
#
# Examples:
#   bash scripts/tools/compute_norm_stats.sh -c configs/train_ksy/example_pi0.yaml

set -euo pipefail

export CUDA_VISIBLE_DEVICES=0

# Defaults
CONFIG_PATH=""

# Parse named arguments
while [[ $# -gt 0 ]]; do
  case $1 in
    -c|--config) CONFIG_PATH="$2"; shift 2 ;;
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

CMD=(python tools/compute_norm_stats.py
  --config_path "$CONFIG_PATH"
)

echo "=========================================="
echo "Compute Norm Stats"
echo "=========================================="
echo "Config:          $CONFIG_PATH"
echo "=========================================="
echo ""

"${CMD[@]}"
