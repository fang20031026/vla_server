#!/bin/bash
# Remove episodes from a LeRobot dataset and renumber subsequent episodes.
#
# Usage:
#   bash scripts/tools/lerobot_dataset/remove_lerobot_episode.sh -d <path> -e <episodes>
#
# Options:
#   -d, --dataset_path  Path to dataset directory (required)
#   -e, --episodes      Episodes to remove (e.g., 1,5,10 or 1-10 or 1,5,10-20) (required)
#
# Example:
#   bash scripts/tools/lerobot_dataset/remove_lerobot_episode.sh -d /path/to/dataset -e 85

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

source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
setup_paths
activate_conda

require_var "dataset_path" "$DATASET_PATH"
require_var "episodes" "$EPISODES"
require_file "tools/lerobot_dataset/remove_lerobot_episode.py" "Remove script"

log_header "Remove LeRobot Episodes"
log_kv "dataset_path" "$DATASET_PATH"
log_kv "episodes" "$EPISODES"
log_separator
echo ""

exec python tools/lerobot_dataset/remove_lerobot_episode.py "$DATASET_PATH" --episodes "$EPISODES"
