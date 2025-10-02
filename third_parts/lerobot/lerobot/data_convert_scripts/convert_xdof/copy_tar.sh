#!/bin/bash
set -euo pipefail
IFS=$'\n\t'

export PYTHONWARNINGS="ignore:The video decoding and encoding capabilities of torchvision are deprecated:UserWarning"
source /home/xavierzeng/workspace/miniconda3/bin/activate
conda activate rldf2lerobot

# 任务列表（不带 .tar 后缀，只写目录名）
tasks=(
    "bus_table_placing_dishes_into_a_plastic_bin_up_to_10"
    "folding_skirt"
    "folding_tank_top"
    "folding_trousers"
    "folding_tshirt"
    "folding_tshirt_pile_and_stacking"
    "fold_shorts"
    "organize_condiment_bottles"
    "organize_makeup"
    "place_fake_bread"
    "place_fake_bread_into_grocery_bag"
    "place_fake_fruits_into_grocery_bag"
    "place_organize_canned_foods_onto_shelf"
)

# 源目录和目标目录
source_base="/home/xavierzeng/workspace/mnt/data/xdof"
destination_dir="/home/xavierzeng/workspace/mnt/nas_data/lerobot_datasets/xdof_dataset"

# 确保目标目录存在
# mkdir -p "${destination_dir}"

for name in "${tasks[@]}"; do
    src_dir="${source_base}/${name}"
    tar_file="${name}.tar"

    # 1. 检查源目录
    if [ ! -d "${src_dir}" ]; then
        echo "⚠️  源目录不存在：${src_dir}，跳过"
        continue
    fi

    # 2. 在当前工作目录（或 /tmp）生成 tar
    echo "📦 打包目录 ${src_dir} → ${tar_file}"
    cd "${source_base}" || exit 1
    tar -cvf "${tar_file}" "${name}"

    # 3. 复制到目标
    cd "${source_base}" || exit 1
    echo "📋 复制 ${tar_file} → ${destination_dir}/"
    cp -v "${tar_file}" "${destination_dir}/"

    # 4. 清理：删除本地的 tar 文件（如果不想留在本地）
    rm -f "${tar_file}"

    # # 5. 可选：删除源目录
    rm -rf "${src_dir}"

    echo "✅  任务 ${name} 完成"
done

echo "🎉 全部任务完成"
