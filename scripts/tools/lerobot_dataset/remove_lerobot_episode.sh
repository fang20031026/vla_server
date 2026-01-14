#!/bin/bash
# Remove episodes from a LeRobot dataset and renumber subsequent episodes.
# Supports removing multiple episodes at once.
#
# Usage:
#   bash scripts/tools/remove_lerobot_episode.sh -d <path> -e <episodes>
#
# Options:
#   -d, --dataset_path  Path to dataset directory (required)
#   -e, --episodes      Episodes to remove (e.g., 1,5,10 or 1-10 or 1,5,10-20) (required)
#
# Example:
#   bash scripts/tools/remove_lerobot_episode.sh -d /path/to/dataset -e 85

set -euo pipefail

DATASET_PATH=""
EPISODES=""

while [[ $# -gt 0 ]]; do
  case $1 in
    -d|--dataset_path) DATASET_PATH="$2"; shift 2 ;;
    -e|--episodes)     EPISODES="$2"; shift 2 ;;
    *) echo "Unknown argument: $1" >&2; exit 1 ;;
  esac
done

[[ -z "$DATASET_PATH" ]] && { echo "Error: --dataset_path is required" >&2; exit 1; }
[[ -z "$EPISODES" ]] && { echo "Error: --episodes is required" >&2; exit 1; }

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../../.." && pwd)"
cd "$REPO_ROOT"

source "$REPO_ROOT/scripts/common/conda.sh"
conda_activate_env

REMOVE_SCRIPT="tools/lerobot_dataset/remove_lerobot_episode.py"
[[ -f "$REMOVE_SCRIPT" ]] || { echo "Remove script not found: $REMOVE_SCRIPT" >&2; exit 1; }

echo "=========================================="
echo "Remove LeRobot Episodes"
echo "=========================================="
echo "dataset_path: $DATASET_PATH"
echo "episodes:     $EPISODES"
echo "=========================================="
echo ""

CMD=(python "$REMOVE_SCRIPT"
  "$DATASET_PATH"
  --episodes "$EPISODES"
)

"${CMD[@]}"
