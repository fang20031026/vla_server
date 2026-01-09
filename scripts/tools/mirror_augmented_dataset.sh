#!/bin/bash
# Generate mirrored (horizontally flipped) version of LeRobot dataset for data augmentation.
#
# Usage:
#   bash scripts/tools/mirror_augmented_dataset.sh -i <subdir> [-o <subdir>] [--base_path PATH] [--repo_id ID] [--max_workers N]
#
# Options:
#   -i, --input_dir   Input dataset subdirectory name (required)
#   -o, --output_dir  Output subdirectory name (defaults to input_dir_flip)
#       --base_path   Base path for input/output directories (default: /kpfs-regular/share_space/data/lerobot_data_so3)
#       --repo_id     LeRobot dataset repo_id (default: lerobot_so3_data_30hz)
#       --max_workers Max workers for video processing (default: 4)
#
# Example:
#   bash scripts/tools/mirror_augmented_dataset.sh -i 20251220_pick_umi_1
#   bash scripts/tools/mirror_augmented_dataset.sh -i 20251220_pick_umi_1 -o 20251220_pick_umi_1_flip --base_path /data/lerobot
#   bash scripts/tools/mirror_augmented_dataset.sh -i 20251220_pick_umi_1 --repo_id lerobot_so3_data_30hz

set -euo pipefail

INPUT_DIR="Fold_clothes_Right_untidy"
OUTPUT_DIR=""
BASE_PATH="/home/xavierzeng/workspace/mnt/data/lerobot_dataset/Fold_clothes"
REPO_ID="lerobot_so3_data_30hz"
MAX_WORKERS=4

while [[ $# -gt 0 ]]; do
  case $1 in
    -i|--input_dir)   INPUT_DIR="$2"; shift 2 ;;
    -o|--output_dir)  OUTPUT_DIR="$2"; shift 2 ;;
    --base_path)      BASE_PATH="$2"; shift 2 ;;
    --repo_id)        REPO_ID="$2"; shift 2 ;;
    --max_workers)    MAX_WORKERS="$2"; shift 2 ;;
    *) echo "Unknown argument: $1" >&2; exit 1 ;;
  esac
done

[[ -z "$INPUT_DIR" ]] && { echo "Error: --input_dir is required" >&2; exit 1; }

# Resolve full paths
FULL_INPUT_DIR="${BASE_PATH%/}/${INPUT_DIR}"
if [[ -n "$OUTPUT_DIR" ]]; then
  FULL_OUTPUT_DIR="${BASE_PATH%/}/${OUTPUT_DIR}"
else
  FULL_OUTPUT_DIR="${FULL_INPUT_DIR}_flip"
fi

[[ -d "$FULL_INPUT_DIR" ]] || { echo "Input dir not found: $FULL_INPUT_DIR" >&2; exit 1; }

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
cd "$REPO_ROOT"

source "$REPO_ROOT/scripts/common/conda.sh"
conda_activate_env

MIRROR_SCRIPT="tools/lerobot_dataset/mirror_augmented_dataset.py"
[[ -f "$MIRROR_SCRIPT" ]] || { echo "Mirror script not found: $MIRROR_SCRIPT" >&2; exit 1; }

# Build command
CMD=(python "$MIRROR_SCRIPT"
  --input-dir "$FULL_INPUT_DIR"
  --output-dir "$FULL_OUTPUT_DIR"
  --repo-id "$REPO_ID"
  --max-workers "$MAX_WORKERS"
)

echo "=========================================="
echo "Mirror Augmented Dataset Generator"
echo "=========================================="
echo "base_path:    $BASE_PATH"
echo "input_dir:    $FULL_INPUT_DIR"
echo "output_dir:   $FULL_OUTPUT_DIR"
echo "repo_id:      $REPO_ID"
echo "max_workers:  $MAX_WORKERS"
echo "=========================================="
echo ""

exec "${CMD[@]}"
