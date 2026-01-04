#!/bin/bash
# Merge multiple LeRobot datasets into one.
#
# Usage:
#   bash scripts/tools/merge_lerobot_datasets.sh -i <dir1,dir2,...> -o <dir> [--root_dir DIR] [--repo_id ID] [--chunk_size N] [--max_workers N]
#
# Options:
#   -i, --input_dirs  Comma-separated dataset directories (required)
#   -o, --output_dir  Output directory (required)
#       --root_dir    Prefix for relative paths
#       --repo_id     Append repo_id to input/output dirs
#       --chunk_size  Chunk size (default: 1000)
#       --max_workers Max workers (default: 20)
#
# Example:
#   bash scripts/tools/merge_lerobot_datasets.sh -i "A,B,C" -o Merged --root_dir /data/lerobot --repo_id lerobot_so3_data_30hz

set -euo pipefail

INPUT_DIRS=""
OUTPUT_DIR=""
ROOT_DIR=""
REPO_ID=""
CHUNK_SIZE=1000
MAX_WORKERS=20

while [[ $# -gt 0 ]]; do
  case $1 in
    -i|--input_dirs)  INPUT_DIRS="$2"; shift 2 ;;
    -o|--output_dir)  OUTPUT_DIR="$2"; shift 2 ;;
    --root_dir)       ROOT_DIR="$2"; shift 2 ;;
    --repo_id)        REPO_ID="$2"; shift 2 ;;
    --chunk_size)     CHUNK_SIZE="$2"; shift 2 ;;
    --max_workers)    MAX_WORKERS="$2"; shift 2 ;;
    *) echo "Unknown argument: $1" >&2; exit 1 ;;
  esac
done

[[ -z "$INPUT_DIRS" ]] && { echo "Error: --input_dirs is required" >&2; exit 1; }
[[ -z "$OUTPUT_DIR" ]] && { echo "Error: --output_dir is required" >&2; exit 1; }

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
cd "$REPO_ROOT"

source "$REPO_ROOT/scripts/common/conda.sh"
conda_activate_env

MERGE_SCRIPT="tools/lerobot_dataset/merge_lerobot_datasets.py"
[[ -f "$MERGE_SCRIPT" ]] || { echo "Merge script not found: $MERGE_SCRIPT" >&2; exit 1; }

IFS=',' read -r -a INPUT_DIR_LIST <<< "$INPUT_DIRS"

RESOLVED_INPUTS=()
for d in "${INPUT_DIR_LIST[@]}"; do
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

[[ ${#RESOLVED_INPUTS[@]} -gt 0 ]] || { echo "Error: empty --input_dirs" >&2; exit 1; }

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
echo "dataset_dirs:    $INPUT_DIRS_JOINED"
echo "output_dir:      $OUT"
echo "chunk_size:      $CHUNK_SIZE"
echo "max_workers:     $MAX_WORKERS"
echo "=========================================="
echo ""

exec python "$MERGE_SCRIPT" \
  --dataset-dirs "$INPUT_DIRS_JOINED" \
  --output-dir "$OUT" \
  --chunk-size "$CHUNK_SIZE" \
  --max-workers "$MAX_WORKERS"

