#!/bin/bash
set -euo pipefail
IFS=$'\n\t'

export PYTHONWARNINGS="ignore:The video decoding and encoding capabilities of torchvision are deprecated:UserWarning"
source /home/xavierzeng/workspace/miniconda3/bin/activate
conda activate rldf2lerobot

# 任务列表（不带 .tar 后缀，只写目录名）
tasks=(
    # "Fold_shorts_on_the_bed_520"
    # "Fold_the_towel_509"
    # "Heat_the_food_in_the_microwave_515"
    # "Place_items_in_the_bag_508"
    # "Prepare_breakfast_507"
    # "Restock_supermarket_snacks_504"
    # "Restock_supermarket_snacks_506"
    # "Return_the_showerhead_to_its_holder_511"
    # "Sort_maternity_and_baby_products_505"
    # "Stack_dishcloth_on_the_kitchen_countertop_510"
    # "Wipe_the_whiteboard_512"
    # "Disinfect_the_countertop_551"
    # "Sort_light_and_dark_clothes_547"
    # "Hang_clothes_with_hanger_414"
    # "Wash_the_dishes_and_silverware_545"
    # "Iron_clothes_440"
    # "Wash_the_pot_and_spatula_544"
    # "Peel_fruits_and_vegetables_550"
    # "Flatten_and_fold_shorts_561"
    # "Fold_shorts_555"
    # "Packing_schoolbag_556"
    # "Place_goods_from_the_material_box_onto_the_shelves_566"
    # "Place_goods_from_the_material_box_onto_the_shelves_567"
    # "Place_goods_from_the_material_box_onto_the_shelves_568"
    # "Pour_water_558"
    # "Remove_the_baked_dessert_from_the_oven_563"
    # "Arrange_fruits_in_a_fruit_bowl_593"
    # "Chop_vegetables_into_cubes_with_a_dicer_604"
    # "Fold_T-shirts_616"
    # "Grab_the_toy_619"
    # "Hang_the_key_on_the_hook_and_place_the_bag_in_the_storage_box_600"
    # "Insert_the_pen_cap_613"
    # "Pack_permanent_magnet_ingots_584"
    # "Pack_the_box_securely_588"
    # "Pick_up_the_pen_on_the_desk_and_place_it_in_the_pen_holder_587"
    # "Place_the_desktop_items_into_the_felt_bag_590"
    # "Place_the_inner_pot_with_rice_into_the_rice_cooker_to_cook_596"
    # "Pour_the_tea_598"
    # "Restock_the_hanging_basket_area_597"
    # "Restock_the_hanging_basket_area_602"
    # "Restock_the_hanging_basket_area_609"
    # "Scan_and_package_the_goods_607"
    # "Scan_the_code_to_pack_603"
    # "Shred_vegetables_with_a_slicer_589"
    # "Add_the_seasoning_to_the_pot_621"
    # "Pack_the_medicines_709"
    # "Close_the_curtains_688"
    # "Place_name_tags_708"
    # "Draw_the_curtains_692"
    # "Restock_tea_bags_698"
    # "Fold_the_shorts_658"
    # "Serve_the_meal_682"
    # "Fold_the_shorts_681"
    # "Serve_the_meal_683"
    # "Hammer_the_toy_664"
    # "Turn_on_the_fan_695"
    # "Lower_the_curtain_689"
    # "Twist_the_bottle_cap_707"
    # "Carry_bottled_water_712"
    # "Insert_the_key_and_open_the_door_715"
    # "Mop_the_floor_711"
    # "Open_the_door_and_turn_off_the_light_714"
    # "Stamp_the_document_and_place_the_reimbursement_form_in_the_reimbursement_box_716"
    "Fold_the_shorts_599"
)

# 源目录和目标目录
source_base="/home/xavierzeng/workspace/mnt/data/lerobot_datasets/agibot"
destination_dir="/home/xavierzeng/workspace/mnt/nas_data/lerobot_datasets/agibot_dataset"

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

    # 5. 可选：删除源目录
    rm -rf "${src_dir}"

    echo "✅  任务 ${name} 完成"
done

echo "🎉 全部任务完成"
