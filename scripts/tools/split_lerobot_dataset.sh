#!/bin/bash
# Split a LeRobot dataset into multiple datasets by episode id boundaries.
#
# Usage:
#   bash scripts/tools/split_lerobot_dataset.sh -i <dir> -o <dir> -s <ids> [--root_dir DIR] [--repo_id ID] [--chunk_size N] [--max_workers N] [--output_name_prefix NAME]
#
# Options:
#   -i, --input_dir          Input dataset directory (required)
#   -o, --output_root_dir    Output root directory (required)
#   -s, --split_episode_ids  Comma-separated split points (required)
#       --root_dir           Prefix for relative paths
#       --repo_id            Append repo_id to input_dir and pass through
#       --chunk_size         Chunk size (optional)
#       --max_workers        Max workers (default: 16)
#       --output_name_prefix Output name prefix (optional)
#
# Example:
#   bash scripts/tools/split_lerobot_dataset.sh -i Fold_clothes_Right -o Fold_clothes_Right_splits -s 300,600,900 --root_dir /data/lerobot --repo_id lerobot_so3_data_30hz

set -euo pipefail

INPUT_DIR=""
OUTPUT_ROOT_DIR=""
SPLIT_EPISODE_IDS=""
ROOT_DIR=""
REPO_ID=""
CHUNK_SIZE=""
MAX_WORKERS=16
OUTPUT_NAME_PREFIX=""

while [[ $# -gt 0 ]]; do
  case $1 in
    -i|--input_dir)          INPUT_DIR="$2"; shift 2 ;;
    -o|--output_root_dir)    OUTPUT_ROOT_DIR="$2"; shift 2 ;;
    -s|--split_episode_ids)  SPLIT_EPISODE_IDS="$2"; shift 2 ;;
    --root_dir)              ROOT_DIR="$2"; shift 2 ;;
    --repo_id)               REPO_ID="$2"; shift 2 ;;
    --chunk_size)            CHUNK_SIZE="$2"; shift 2 ;;
    --max_workers)           MAX_WORKERS="$2"; shift 2 ;;
    --output_name_prefix)    OUTPUT_NAME_PREFIX="$2"; shift 2 ;;
    *) echo "Unknown argument: $1" >&2; exit 1 ;;
  esac
done

[[ -z "$INPUT_DIR" ]] && { echo "Error: --input_dir is required" >&2; exit 1; }
[[ -z "$OUTPUT_ROOT_DIR" ]] && { echo "Error: --output_root_dir is required" >&2; exit 1; }
[[ -z "$SPLIT_EPISODE_IDS" ]] && { echo "Error: --split_episode_ids is required" >&2; exit 1; }

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
cd "$REPO_ROOT"

source "$REPO_ROOT/scripts/common/conda.sh"
conda_activate_env

SPLIT_SCRIPT="tools/lerobot_dataset/split_lerobot_dataset.py"
[[ -f "$SPLIT_SCRIPT" ]] || { echo "Split script not found: $SPLIT_SCRIPT" >&2; exit 1; }

IN_PATH="$INPUT_DIR"
OUT_ROOT="$OUTPUT_ROOT_DIR"

if [[ -n "$ROOT_DIR" && "$IN_PATH" != /* ]]; then
  IN_PATH="${ROOT_DIR%/}/$IN_PATH"
fi
if [[ -n "$ROOT_DIR" && "$OUT_ROOT" != /* ]]; then
  OUT_ROOT="${ROOT_DIR%/}/$OUT_ROOT"
fi
if [[ -n "$REPO_ID" ]]; then
  IN_PATH="${IN_PATH%/}/$REPO_ID"
fi

[[ -d "$IN_PATH" ]] || { echo "Input dir not found: $IN_PATH" >&2; exit 1; }
mkdir -p "$OUT_ROOT"

IFS=',' read -r -a IDS <<< "$SPLIT_EPISODE_IDS"
[[ ${#IDS[@]} -gt 0 ]] || { echo "Error: empty --split_episode_ids" >&2; exit 1; }

SPLIT_ARGS=(
  --input-dir "$IN_PATH"
  --output-root-dir "$OUT_ROOT"
  --split-episode-ids "${IDS[@]}"
  --max-workers "$MAX_WORKERS"
)
if [[ -n "$CHUNK_SIZE" ]]; then
  SPLIT_ARGS+=(--chunk-size "$CHUNK_SIZE")
fi
if [[ -n "$OUTPUT_NAME_PREFIX" ]]; then
  SPLIT_ARGS+=(--output-name-prefix "$OUTPUT_NAME_PREFIX")
fi
if [[ -n "$REPO_ID" ]]; then
  SPLIT_ARGS+=(--repo-id "$REPO_ID")
fi

echo "=========================================="
echo "Split LeRobot Dataset"
echo "=========================================="
echo "input_dir:        $IN_PATH"
echo "output_root_dir:  $OUT_ROOT"
echo "split_episode_ids:${SPLIT_EPISODE_IDS}"
echo "max_workers:      $MAX_WORKERS"
if [[ -n "$CHUNK_SIZE" ]]; then
  echo "chunk_size:       $CHUNK_SIZE"
fi
if [[ -n "$OUTPUT_NAME_PREFIX" ]]; then
  echo "output_prefix:    $OUTPUT_NAME_PREFIX"
fi
if [[ -n "$REPO_ID" ]]; then
  echo "repo_id:          $REPO_ID"
fi
echo "=========================================="
echo ""

exec python "$SPLIT_SCRIPT" "${SPLIT_ARGS[@]}"

