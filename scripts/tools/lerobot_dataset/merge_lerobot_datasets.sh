#!/bin/bash
# Merge multiple LeRobot datasets into one.
#
# Usage:
#   bash scripts/tools/lerobot_dataset/merge_lerobot_datasets.sh -o <dir> [options]
#
# Options:
#   -o, --output_dir  Output directory (required)
#   -r, --root_dir    Prefix for relative paths
#   -R, --repo_id     Append repo_id to input/output dirs
#   -C, --chunk_size  Chunk size (default: 1000)
#   -w, --max_workers Max workers (default: 20)
#   -d, --dataset     Add a dataset path (can be repeated)
#
# Example:
#   bash scripts/tools/lerobot_dataset/merge_lerobot_datasets.sh \
#     -o Merged -r /data/lerobot -R lerobot_so3_data_30hz \
#     -d dataset_dir_1 -d dataset_dir_2

set -euo pipefail

# Configuration
ROOT_DIR=""
REPO_ID=""
OUTPUT_DIR=""
CHUNK_SIZE=1000
MAX_WORKERS=20
DATASETS=(
# Add dataset paths here, one per line:
# "dataset_dir_1"
# "dataset_dir_2"
)

# Parse arguments
while [[ $# -gt 0 ]]; do
    case $1 in
        -o|--output_dir)  OUTPUT_DIR="$2"; shift 2 ;;
        -r|--root_dir)    ROOT_DIR="$2"; shift 2 ;;
        -R|--repo_id)     REPO_ID="$2"; shift 2 ;;
        -C|--chunk_size)  CHUNK_SIZE="$2"; shift 2 ;;
        -w|--max_workers) MAX_WORKERS="$2"; shift 2 ;;
        -d|--dataset)     DATASETS+=("$2"); shift 2 ;;
        *) echo "Unknown argument: $1" >&2; exit 1 ;;
    esac
done

# Validate required arguments
[[ -z "$OUTPUT_DIR" ]] && { echo "Error: --output_dir is required" >&2; exit 1; }
[[ ${#DATASETS[@]} -eq 0 ]] && { echo "Error: no datasets specified. Add to DATASETS array or use -d option" >&2; exit 1; }

# Setup environment
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../../.." && pwd)"
cd "$REPO_ROOT"

source "$REPO_ROOT/scripts/common/conda.sh"
conda_activate_env

MERGE_SCRIPT="tools/lerobot_dataset/merge_lerobot_datasets.py"
[[ -f "$MERGE_SCRIPT" ]] || { echo "Merge script not found: $MERGE_SCRIPT" >&2; exit 1; }

# Resolve input paths
resolve_path() {
    local path="$1"
    [[ -n "$ROOT_DIR" && "$path" != /* ]] && path="${ROOT_DIR%/}/$path"
    [[ -n "$REPO_ID" ]] && path="${path%/}/$REPO_ID"
    echo "$path"
}

RESOLVED_INPUTS=()
for d in "${DATASETS[@]}"; do
    [[ -z "$d" ]] && continue
    resolved=$(resolve_path "$d")
    [[ -d "$resolved" ]] || { echo "Input dir not found: $resolved" >&2; exit 1; }
    RESOLVED_INPUTS+=("$resolved")
done

[[ ${#RESOLVED_INPUTS[@]} -eq 0 ]] && { echo "Error: empty DATASETS" >&2; exit 1; }

# Resolve output path
OUT=$(resolve_path "$OUTPUT_DIR")

# Join input directories
INPUT_DIRS_JOINED=$(IFS=,; echo "${RESOLVED_INPUTS[*]}")

# Print configuration
echo "=========================================="
echo "Merge LeRobot Datasets"
echo "=========================================="
echo "input_dirs:      $INPUT_DIRS_JOINED"
echo "output_dir:      $OUT"
echo "chunk_size:      $CHUNK_SIZE"
echo "max_workers:     $MAX_WORKERS"
echo "=========================================="
echo ""

exec python "$MERGE_SCRIPT" \
    --input_dirs "$INPUT_DIRS_JOINED" \
    --output_dir "$OUT" \
    --chunk_size "$CHUNK_SIZE" \
    --max_workers "$MAX_WORKERS"
