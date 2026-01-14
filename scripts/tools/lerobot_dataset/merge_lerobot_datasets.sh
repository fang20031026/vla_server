#!/bin/bash
# Merge multiple LeRobot datasets into one.
#
# Usage:
#   bash scripts/tools/merge_lerobot_datasets.sh [-o <dir>] [-r DIR] [-R ID] [-C N] [-w N] [-d SPEC]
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
#   Edit DATASETS array below, then run:
#   bash scripts/tools/merge_lerobot_datasets.sh -o Merged --root_dir /data/lerobot --repo_id lerobot_so3_data_30hz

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
# "dataset_dir_3"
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

[[ -z "$OUTPUT_DIR" ]] && { echo "Error: --output_dir is required" >&2; exit 1; }
[[ ${#DATASETS[@]} -gt 0 ]] || { echo "Error: no datasets specified. Add to DATASETS array or use -d option" >&2; exit 1; }

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../../.." && pwd)"
cd "$REPO_ROOT"

source "$REPO_ROOT/scripts/common/conda.sh"
conda_activate_env

MERGE_SCRIPT="tools/lerobot_dataset/merge_lerobot_datasets.py"
[[ -f "$MERGE_SCRIPT" ]] || { echo "Merge script not found: $MERGE_SCRIPT" >&2; exit 1; }

RESOLVED_INPUTS=()
for d in "${DATASETS[@]}"; do
  [[ -z "$d" ]] && continue
  if [[ -n "$ROOT_DIR" && "$d" != /* ]]; then
    d="${ROOT_DIR%/}/$d"
  fi
  if [[ -n "$REPO_ID" ]]; then
    d="${d%/}/$REPO_ID"
  fi
  [[ -d "$d" ]] || { echo "Input dir not found: $d" >&2; exit 1; }
  RESOLVED_INPUTS+=("$d")
done

[[ ${#RESOLVED_INPUTS[@]} -gt 0 ]] || { echo "Error: empty DATASETS" >&2; exit 1; }

OUT="$OUTPUT_DIR"
if [[ -n "$ROOT_DIR" && "$OUT" != /* ]]; then
  OUT="${ROOT_DIR%/}/$OUT"
fi
if [[ -n "$REPO_ID" ]]; then
  OUT="${OUT%/}/$REPO_ID"
fi

INPUT_DIRS_JOINED="$(printf "%s," "${RESOLVED_INPUTS[@]}")"
INPUT_DIRS_JOINED="${INPUT_DIRS_JOINED%,}"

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
