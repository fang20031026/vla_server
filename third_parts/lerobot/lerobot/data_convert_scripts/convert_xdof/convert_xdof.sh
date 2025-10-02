#!/bin/bash

BASE_DIR="/home/xavierzeng/workspace/mnt/nas_data/astribot_dataset/xdof/xdof_dataset"
ROOT_PATH="/home/xavierzeng/workspace/mnt/data/xdof"
SCRIPT_DIR="/home/xavierzeng/workspace/code/lerobot/lerobot/data_convert_scripts/convert_xdof"
GPU_IDX=0

SUBDIR_LIST=(
    # "bus_table_placing_mixed_dishes_glasses_into_a_plastic_bin_up_to_10"
    "folding_towel"
)

Coarse_task_list=(
    "Organize a towel."
)


cd "$SCRIPT_DIR" || { echo "❌ Failed to cd into $SCRIPT_DIR"; exit 1; }

for idx in "${!SUBDIR_LIST[@]}"; do
  SUBDIR="${SUBDIR_LIST[$idx]}"
  COARSE_TASK="${Coarse_task_list[$idx]}"

  echo "========== 处理 $SUBDIR =========="

  CUDA_VISIBLE_DEVICES=$GPU_IDX \
    python convert_xdof_to_lerobot.py \
      --raw-path "$BASE_DIR" \
      --root-path "$ROOT_PATH" \
      --task_dir "$SUBDIR" \
      --coarse_task "$COARSE_TASK"

done
echo "🎉🎉🎉 所有文件夹全部处理完成！"