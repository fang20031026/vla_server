#!/usr/bin/env bash
set -euo pipefail

# ============================================================================
# Configuration
# ============================================================================
# Root directory (used to convert relative paths to absolute paths)
ROOT_DIR="/home/xavierzeng/workspace/mnt/data/lerobot_dataset/Fold_clothes"
# Example: ROOT_DIR="/home/xavierzeng/workspace/mnt/data/lerobot_dataset/Fold_clothes"
# Input directories list
INPUT_DIRS=(
    "0828_Fold_clothes_s1_19_right"
    "20250917_fold_clothes_second_s1_26_right"
    "20250917_fold_clothes_second_s1_26_right"
    "20251126_Diversity_Folding_clothes_S1_42_horizon_paved_2_right"
    "20251127_Diversity_Folding_clothes_S1_42_horizon_paved_1_right"
    "20251201_Diversity_Folding_clothes_S1_5_horizon_paved_1_right"
    "20251202_Diversity_Folding_clothes_S1_5_horizon_paved_1_right"
    "20251204_Diversity_Folding_clothes_S1_30_horizon_paved_1_right"
    "20251205_Diversity_Folding_clothes_S1_10_horizon_paved_2_right"
    "20251219_RL_clothes_Fold_clothes_S1_19_3_right"
    "20251219_RL_clothes_Fold_clothes_S1_19_right_1_right"
)
# Output directory
OUTPUT_DIR="/home/xavierzeng/workspace/mnt/data/lerobot_dataset/Fold_clothes/Fold_clothes_Right"
# Example: OUTPUT_DIR="/home/xavierzeng/workspace/mnt/data/lerobot_dataset/Fold_clothes_merged"

# Other parameters
CHUNK_SIZE=1000
MAX_WORKERS=20
REPO_ID="lerobot_so3_data_30hz"

# ============================================================================

# Validate configuration
if [[ ${#INPUT_DIRS[@]} -eq 0 || -z "$OUTPUT_DIR" ]]; then
  echo "错误: 请在脚本内部配置 INPUT_DIRS 和 OUTPUT_DIR" >&2
  exit 1
fi

# Build input directory list
INPUT_DIR_LIST=("${INPUT_DIRS[@]}")

# Process root directory: convert relative paths to absolute paths
if [[ -n "$ROOT_DIR" ]]; then
  __TMP_LIST=()
  for d in "${INPUT_DIR_LIST[@]}"; do
    d_trimmed=$(printf "%s" "$d" | xargs)
    if [[ -z "$d_trimmed" ]]; then
      continue
    fi
    if [[ "$d_trimmed" == /* ]]; then
      # Absolute path, keep as-is
      __TMP_LIST+=("$d_trimmed")
    else
      # Relative path, prepend ROOT_DIR
      __TMP_LIST+=("${ROOT_DIR%/}/$d_trimmed")
    fi
  done
  INPUT_DIR_LIST=("${__TMP_LIST[@]}")
fi

# Append REPO_ID to each input directory and output directory
if [[ -n "$REPO_ID" ]]; then
  __TMP_LIST=()
  for d in "${INPUT_DIR_LIST[@]}"; do
    __TMP_LIST+=("${d%/}/$REPO_ID")
  done
  INPUT_DIR_LIST=("${__TMP_LIST[@]}")
  OUTPUT_DIR="${OUTPUT_DIR%/}/$REPO_ID"
fi

# Validate input directories exist
for d in "${INPUT_DIR_LIST[@]}"; do
  d_trimmed=$(printf "%s" "$d" | xargs)
  if [[ ! -d "$d_trimmed" ]]; then
    echo "错误: 输入目录不存在: $d_trimmed" >&2
    exit 1
  fi
done

# Find Python interpreter
if command -v python3 >/dev/null 2>&1; then
  PYTHON=python3
elif command -v python >/dev/null 2>&1; then
  PYTHON=python
else
  echo "未找到 python3/python，请先安装 Python" >&2
  exit 1
fi

# Get merge script path
SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
PROJECT_ROOT=$(realpath "$SCRIPT_DIR/../..")
MERGE_SCRIPT="$PROJECT_ROOT/tools/merge_lerobot_datasets.py"

# Check script exists
if [[ ! -f "$MERGE_SCRIPT" ]]; then
  echo "错误: 合并脚本不存在: $MERGE_SCRIPT" >&2
  exit 1
fi

# Join input directories with comma
INPUT_DIRS_JOINED=$(printf "%s," "${INPUT_DIR_LIST[@]}")
INPUT_DIRS_JOINED=${INPUT_DIRS_JOINED%,}

echo "[INFO] 合并数据集: $INPUT_DIRS_JOINED"
echo "[INFO] 输出目录: $OUTPUT_DIR"
echo "[INFO] chunk-size=$CHUNK_SIZE, max-workers=$MAX_WORKERS"
if [[ -n "$REPO_ID" ]]; then
  echo "[INFO] repo-id 已追加到路径: $REPO_ID"
fi

# Execute merge script
exec "$PYTHON" "$MERGE_SCRIPT" \
  --dataset-dirs "$INPUT_DIRS_JOINED" \
  --output-dir "$OUTPUT_DIR" \
  --chunk-size "$CHUNK_SIZE" \
  --max-workers "$MAX_WORKERS"


