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
#     -o Merged -r /data/lerobot -R lerobot_so3_data_30hz -d dataset1 -d dataset2

set -euo pipefail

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

source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
setup_paths
activate_conda

require_var "output_dir" "$OUTPUT_DIR"
[[ ${#DATASETS[@]} -eq 0 ]] && { echo "Error: no datasets specified. Add to DATASETS array or use -d option" >&2; exit 1; }
require_file "tools/lerobot_dataset/merge_lerobot_datasets.py" "Merge script"

# Resolve input paths
RESOLVED_INPUTS=()
for d in "${DATASETS[@]}"; do
  [[ -z "$d" ]] && continue
  resolved=$(resolve_path "$d" "$ROOT_DIR" "$REPO_ID")
  require_dir "$resolved" "Input dir"
  RESOLVED_INPUTS+=("$resolved")
done

[[ ${#RESOLVED_INPUTS[@]} -eq 0 ]] && { echo "Error: empty DATASETS" >&2; exit 1; }

# Resolve output path
OUT=$(resolve_path "$OUTPUT_DIR" "$ROOT_DIR" "$REPO_ID")

# Join input directories
INPUT_DIRS_JOINED=$(IFS=,; echo "${RESOLVED_INPUTS[*]}")

log_header "Merge LeRobot Datasets"
log_kv "input_dirs" "$INPUT_DIRS_JOINED"
log_kv "output_dir" "$OUT"
log_kv "chunk_size" "$CHUNK_SIZE"
log_kv "max_workers" "$MAX_WORKERS"
log_separator
echo ""

exec python tools/lerobot_dataset/merge_lerobot_datasets.py \
  --input_dirs "$INPUT_DIRS_JOINED" \
  --output_dir "$OUT" \
  --chunk_size "$CHUNK_SIZE" \
  --max_workers "$MAX_WORKERS"
