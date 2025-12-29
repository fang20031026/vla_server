#!/bin/bash
# Split a LeRobot dataset into multiple datasets by episode id boundaries.
#
# Usage:
#   1) 在脚本内的 “Configuration” 区域配置路径与参数
#   2) 运行：bash scripts/tools/split_lerobot_dataset.sh

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
cd "$REPO_ROOT"

source "$REPO_ROOT/scripts/common/conda.sh"
conda_activate_env

# ============================================================================
# Configuration
# ============================================================================
# Root directory (used to convert relative paths to absolute paths)
# Example: ROOT_DIR="/home/xavierzeng/workspace/mnt/data/lerobot_dataset/Fold_clothes"
ROOT_DIR="/home/xavierzeng/workspace/mnt/data/lerobot_dataset/Fold_clothes"

# Input dataset directory (WITHOUT REPO_ID if you also set REPO_ID below)
# Example: INPUT_DIR="Fold_clothes_Right"
INPUT_DIR="Fold_clothes_Right_tidy"

# Output root directory (will create multiple output datasets under this dir)
# Example: OUTPUT_ROOT_DIR="/home/xavierzeng/workspace/mnt/data/lerobot_dataset/Fold_clothes/splits"
OUTPUT_ROOT_DIR="/home/xavierzeng/workspace/mnt/data/lerobot_dataset/Fold_clothes/Fold_clothes_Right_tidy_splits_900"

# Split points: each id is the FIRST episode of the NEXT split
# Example: SPLIT_EPISODE_IDS=(100 200 350)
SPLIT_EPISODE_IDS=(300 600 900)

# Other parameters
CHUNK_SIZE=1000       # empty means reuse input info.json chunks_size
MAX_WORKERS=16

# Optional: append repo_id to paths (same convention as merge_lerobot_datasets.sh)
REPO_ID="lerobot_so3_data_30hz"

# Optional: output directory name prefix (default: input repo_id directory name)
OUTPUT_NAME_PREFIX="Fold_clothes_Right"

# ============================================================================

if [[ -z "$INPUT_DIR" || -z "$OUTPUT_ROOT_DIR" || ${#SPLIT_EPISODE_IDS[@]} -eq 0 ]]; then
  echo "错误: 请在脚本内部配置 INPUT_DIR / OUTPUT_ROOT_DIR / SPLIT_EPISODE_IDS" >&2
  exit 1
fi

SPLIT_SCRIPT="tools/split_lerobot_dataset.py"
if [[ ! -f "$SPLIT_SCRIPT" ]]; then
  echo "错误: 拆分脚本不存在: $SPLIT_SCRIPT" >&2
  exit 1
fi

IN_PATH="$INPUT_DIR"
OUT_ROOT="$OUTPUT_ROOT_DIR"

if [[ -n "$ROOT_DIR" ]]; then
  if [[ "$IN_PATH" != /* ]]; then
    IN_PATH="${ROOT_DIR%/}/$IN_PATH"
  fi
  if [[ "$OUT_ROOT" != /* ]]; then
    OUT_ROOT="${ROOT_DIR%/}/$OUT_ROOT"
  fi
fi

if [[ -n "$REPO_ID" ]]; then
  IN_PATH="${IN_PATH%/}/$REPO_ID"
fi

SPLIT_ARGS=(
  --input-dir "$IN_PATH"
  --output-root-dir "$OUT_ROOT"
  --split-episode-ids "${SPLIT_EPISODE_IDS[@]}"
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

echo "[INFO] 输入数据集: $IN_PATH"
echo "[INFO] 输出根目录: $OUT_ROOT"
echo "[INFO] 拆分点: ${SPLIT_EPISODE_IDS[*]}"
echo "[INFO] max-workers=$MAX_WORKERS"
if [[ -n "$CHUNK_SIZE" ]]; then
  echo "[INFO] chunk-size=$CHUNK_SIZE"
fi
if [[ -n "$REPO_ID" ]]; then
  echo "[INFO] repo-id 已追加到路径: $REPO_ID"
fi

exec python "$SPLIT_SCRIPT" "${SPLIT_ARGS[@]}"
