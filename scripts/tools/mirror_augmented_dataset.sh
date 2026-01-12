#!/bin/bash
# Generate mirrored (horizontally flipped) version of LeRobot dataset for data augmentation.
# Supports processing multiple datasets in parallel.
#
# Usage:
#   bash scripts/tools/mirror_augmented_dataset.sh [-o <subdir>] [-b PATH] [-R ID] [-w N] [-p N] [-d SPEC]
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
#   bash scripts/tools/mirror_augmented_dataset.sh

set -euo pipefail

DATASETS=(
# Add dataset paths here, one per line:
"Fold_clothes_infer_iter_1"
# "dataset_dir_2"
)
OUTPUT_DIR=""
BASE_PATH="/kpfs-regular/xavier/data/Fold_clothes/Fold_clothes_Right"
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

[[ ${#DATASETS[@]} -gt 0 ]] || { echo "Error: no datasets specified. Add to DATASETS array or use -d option" >&2; exit 1; }

# Validate output_dir is only used with single input
if [[ -n "$OUTPUT_DIR" && ${#DATASETS[@]} -gt 1 ]]; then
  echo "Error: --output_dir can only be used with a single dataset" >&2
  exit 1
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
cd "$REPO_ROOT"

source "$REPO_ROOT/scripts/common/conda.sh"
conda_activate_env

MIRROR_SCRIPT="tools/lerobot_dataset/mirror_augmented_dataset.py"
[[ -f "$MIRROR_SCRIPT" ]] || { echo "Mirror script not found: $MIRROR_SCRIPT" >&2; exit 1; }

# Function to process a single dataset
process_mirror() {
  local input_dir="$1"
  local output_dir="$2"

  local full_input_dir="${BASE_PATH%/}/${input_dir}"
  local full_output_dir
  if [[ -n "$output_dir" ]]; then
    full_output_dir="${BASE_PATH%/}/${output_dir}"
  else
    full_output_dir="${full_input_dir}_flip"
  fi

  if [[ ! -d "$full_input_dir" ]]; then
    echo "[ERROR] Input dir not found: $full_input_dir"
    return 1
  fi

  local CMD=(python "$MIRROR_SCRIPT"
    --input_dir "$full_input_dir"
    --output_dir "$full_output_dir"
    --repo_id "$REPO_ID"
    --max_workers "$MAX_WORKERS"
  )

  echo "=========================================="
  echo "Mirror Augmented Dataset Generator"
  echo "=========================================="
  echo "base_path:    $BASE_PATH"
  echo "input_dir:    $full_input_dir"
  echo "output_dir:   $full_output_dir"
  echo "repo_id:      $REPO_ID"
  echo "max_workers:  $MAX_WORKERS"
  echo "=========================================="
  echo ""

  "${CMD[@]}"
}

echo "=========================================="
echo "Total datasets: ${#DATASETS[@]}, Parallel: $PARALLEL"
echo "=========================================="
echo ""

# Run tasks in parallel with controlled concurrency (batch mode)
total=${#DATASETS[@]}
batch=0

for ((i=0; i<total; i+=PARALLEL)); do
    batch=$((batch + 1))
    batch_end=$((i + PARALLEL))
    if ((batch_end > total)); then
        batch_end=$total
    fi

    echo "[Batch $batch] Starting tasks $((i+1))-$batch_end of $total"

    # Start a batch of tasks
    for ((j=i; j<batch_end; j++)); do
        input_dir="${DATASETS[j]}"

        # Use OUTPUT_DIR only for single dataset mode
        local_output_dir=""
        if [[ ${#DATASETS[@]} -eq 1 && -n "$OUTPUT_DIR" ]]; then
            local_output_dir="$OUTPUT_DIR"
        fi

        echo "  [$(date '+%H:%M:%S')] Starting: $input_dir"
        process_mirror "$input_dir" "$local_output_dir" &
    done

    # Wait for this batch to complete
    wait
    echo "[Batch $batch] Completed"
    echo ""
done

echo ""
echo "=========================================="
echo "All tasks completed!"
echo "=========================================="
