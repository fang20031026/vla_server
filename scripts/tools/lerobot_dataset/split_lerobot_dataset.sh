#!/bin/bash
# Split a LeRobot dataset into multiple datasets by episode id boundaries.
#
# Usage:
#   bash scripts/tools/lerobot_dataset/split_lerobot_dataset.sh -i <dir> -o <dir> -s <ids> [options]
#
# Options:
#   -i, --input_dir          Input dataset directory (required)
#   -o, --output_dir         Output root directory (required)
#   -s, --split_episode_ids  Comma-separated split points (required)
#   -r, --root_dir           Prefix for relative paths
#   -R, --repo_id            Append repo_id to input_dir and pass through
#   -C, --chunk_size         Chunk size (optional)
#   -w, --max_workers        Max workers (default: 16)
#   -P, --output_name_prefix Output name prefix (optional)
#
# Example:
#   bash scripts/tools/lerobot_dataset/split_lerobot_dataset.sh \
#     -i Fold_clothes -o Fold_clothes_splits -s 300,600 -r /data/lerobot -R lerobot_so3_data_30hz

set -euo pipefail

INPUT_DIR=""
OUTPUT_DIR=""
SPLIT_EPISODE_IDS=""
ROOT_DIR=""
REPO_ID=""
CHUNK_SIZE=""
MAX_WORKERS=16
OUTPUT_NAME_PREFIX=""

while [[ $# -gt 0 ]]; do
  case $1 in
    -i|--input_dir)          INPUT_DIR="$2"; shift 2 ;;
    -o|--output_dir)         OUTPUT_DIR="$2"; shift 2 ;;
    -s|--split_episode_ids)  SPLIT_EPISODE_IDS="$2"; shift 2 ;;
    -r|--root_dir)           ROOT_DIR="$2"; shift 2 ;;
    -R|--repo_id)            REPO_ID="$2"; shift 2 ;;
    -C|--chunk_size)         CHUNK_SIZE="$2"; shift 2 ;;
    -w|--max_workers)        MAX_WORKERS="$2"; shift 2 ;;
    -P|--output_name_prefix) OUTPUT_NAME_PREFIX="$2"; shift 2 ;;
    *) echo "Unknown argument: $1" >&2; exit 1 ;;
  esac
done

source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
setup_paths
activate_conda

require_var "input_dir" "$INPUT_DIR"
require_var "output_dir" "$OUTPUT_DIR"
require_var "split_episode_ids" "$SPLIT_EPISODE_IDS"
require_file "tools/lerobot_dataset/split_lerobot_dataset.py" "Split script"

# Resolve paths
IN_PATH=$(resolve_path "$INPUT_DIR" "$ROOT_DIR" "$REPO_ID")
OUT_ROOT=$(resolve_path "$OUTPUT_DIR" "$ROOT_DIR" "")

require_dir "$IN_PATH" "Input dir"
mkdir -p "$OUT_ROOT"

# Parse split episode IDs
IFS=',' read -r -a IDS <<< "$SPLIT_EPISODE_IDS"
[[ ${#IDS[@]} -gt 0 ]] || { echo "Error: empty --split_episode_ids" >&2; exit 1; }

# Build command arguments
CMD_ARGS=(
  --input_dir "$IN_PATH"
  --output_dir "$OUT_ROOT"
  --split_episode_ids "${IDS[@]}"
  --max_workers "$MAX_WORKERS"
)
[[ -n "$CHUNK_SIZE" ]] && CMD_ARGS+=(--chunk_size "$CHUNK_SIZE")
[[ -n "$OUTPUT_NAME_PREFIX" ]] && CMD_ARGS+=(--output_name_prefix "$OUTPUT_NAME_PREFIX")
[[ -n "$REPO_ID" ]] && CMD_ARGS+=(--repo_id "$REPO_ID")

log_header "Split LeRobot Dataset"
log_kv "input_dir" "$IN_PATH"
log_kv "output_dir" "$OUT_ROOT"
log_kv "split_episode_ids" "$SPLIT_EPISODE_IDS"
log_kv "max_workers" "$MAX_WORKERS"
log_kv "chunk_size" "$CHUNK_SIZE"
log_kv "output_prefix" "$OUTPUT_NAME_PREFIX"
log_kv "repo_id" "$REPO_ID"
log_separator
echo ""

exec python tools/lerobot_dataset/split_lerobot_dataset.py "${CMD_ARGS[@]}"
