#!/bin/bash

BASE_DIR="/home/xavierzeng/workspace/mnt/nas_data/temp-data/S1_data/Pick_obj/"
BASE_ROOT="/home/xavierzeng/workspace/data/s1_data_temp/"
SCRIPT_DIR="/home/xavierzeng/workspace/code/lerobot/lerobot/data_convert_scripts"
GPU_IDX=0

SUBDIR_LIST=(
  # "0811/0811_Place_clothes_s1_8"
  "0811/0811_Wipe_stain_s1_8"
  "0811/0811_Plastic_Storage_s1_11"
  "0808/0808_Fold_towels_s1_11"
  "0808/0808_Pack_food_s1_11"
  "0808/0808_Pick_fruits_s1_11_1"
  "0807/0807_pick_clothing_s8"
)
REPO_ID="lerobot_so3_data_30hz"


cd "$SCRIPT_DIR" || { echo "❌ Failed to cd into $SCRIPT_DIR"; exit 1; }

for idx in "${!SUBDIR_LIST[@]}"; do
  SUBDIR="${SUBDIR_LIST[$idx]}"
  REPO_ID="${REPO_ID}"
  RAW_PATH="${BASE_DIR}${SUBDIR}"
  ROOT_PATH="${BASE_ROOT}${SUBDIR}"

  echo "========== 处理 $SUBDIR =========="
  echo "ROOT_PATH: $ROOT_PATH"
  
  # TODO----------------- 新增步骤0: 检测目标hdf5是否包含prompt键值 ------------------
  # echo "🔵 [Step0] 检测 $HDF5_DIR 下的 HDF5 文件是否包含 prompt 键值"
  # python check_hdf5.py "$HDF5_DIR"
  # if [[ $? -ne 0 ]]; then
  #     echo "❌ check_hdf5.py 检测失败，退出"; exit 1
  # fi

  # ------------------ 步骤2: 生成数据集 ------------------
  CUDA_VISIBLE_DEVICES=$GPU_IDX \
    python convert_hdf5_to_lerobot.py \
      --raw-path "$RAW_PATH" \
      --root-path "$ROOT_PATH" \
      --dataset-repo-id "$REPO_ID" \
      --hdf5_compressed True \
      --split False

  echo "✅ 处理完成: ${SUBDIR}"
done
echo "🎉🎉🎉 所有文件夹全部处理完成！"