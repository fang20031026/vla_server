#!/bin/bash
# Generate mirrored (horizontally flipped) version of LeRobot dataset for data augmentation.
# Supports processing multiple datasets in parallel.
#
# Usage:
#   bash scripts/tools/lerobot_dataset/mirror_augmented_dataset.sh [-o <subdir>] [-b PATH] [-R ID] [-w N] [-p N] [-d SPEC]
#
# Options:
#   -d, --dataset     Dataset subdirectory name (can be repeated)
#   -o, --output_dir  Output subdirectory name (only valid with single dataset, defaults to input_dir_flip)
#   -b, --base_path   Base path for input/output directories (default: /kpfs-regular/share_space/data/lerobot_data_so3)
#   -R, --repo_id     LeRobot dataset repo_id (default: lerobot_so3_data_30hz)
#   -w, --max_workers Max workers for video processing per dataset (default: 4)
#   -p, --parallel    Number of datasets to process in parallel (default: 1, sequential)
#
# Example:
#   Edit DATASETS array below, then run:
#   bash scripts/tools/lerobot_dataset/mirror_augmented_dataset.sh

set -euo pipefail

DATASETS=(
# Add dataset paths here, one per line:
"Fold_clothes_shake"
# "dataset_dir_2"
)
OUTPUT_DIR=""
BASE_PATH="/kpfs-regular/xavier/data/Fold_clothes"
REPO_ID="lerobot_so3_data_30hz"
MAX_WORKERS=4
PARALLEL=1

while [[ $# -gt 0 ]]; do
  case $1 in
    -d|--dataset)     DATASETS+=("$2"); shift 2 ;;
    -o|--output_dir)  OUTPUT_DIR="$2"; shift 2 ;;
    -b|--base_path)   BASE_PATH="$2"; shift 2 ;;
    -R|--repo_id)     REPO_ID="$2"; shift 2 ;;
    -w|--max_workers) MAX_WORKERS="$2"; shift 2 ;;
    -p|--parallel)    PARALLEL="$2"; shift 2 ;;
    *) echo "Unknown argument: $1" >&2; exit 1 ;;
  esac
done

source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
setup_paths
activate_conda

[[ ${#DATASETS[@]} -gt 0 ]] || { echo "Error: no datasets specified. Add to DATASETS array or use -d option" >&2; exit 1; }

# Validate output_dir is only used with single input
if [[ -n "$OUTPUT_DIR" && ${#DATASETS[@]} -gt 1 ]]; then
  echo "Error: --output_dir can only be used with a single dataset" >&2
  exit 1
fi

MIRROR_SCRIPT="tools/lerobot_dataset/mirror_augmented_dataset.py"
require_file "$MIRROR_SCRIPT" "Mirror script"

# Process a single dataset
process_mirror() {
  local input_dir="$1"
  local full_input_dir="${BASE_PATH%/}/${input_dir}"
  local full_output_dir

  if [[ ${#DATASETS[@]} -eq 1 && -n "$OUTPUT_DIR" ]]; then
    full_output_dir="${BASE_PATH%/}/${OUTPUT_DIR}"
  else
    full_output_dir="${full_input_dir}_flip"
  fi

  require_dir "$full_input_dir" "Input dir"

  log_header "Mirror Augmented Dataset Generator"
  log_kv "base_path" "$BASE_PATH"
  log_kv "input_dir" "$full_input_dir"
  log_kv "output_dir" "$full_output_dir"
  log_kv "repo_id" "$REPO_ID"
  log_kv "max_workers" "$MAX_WORKERS"
  log_separator
  echo ""

  python "$MIRROR_SCRIPT" \
    --input_dir "$full_input_dir" \
    --output_dir "$full_output_dir" \
    --repo_id "$REPO_ID" \
    --max_workers "$MAX_WORKERS"
}

run_parallel_batches "$PARALLEL" process_mirror "${DATASETS[@]}"
