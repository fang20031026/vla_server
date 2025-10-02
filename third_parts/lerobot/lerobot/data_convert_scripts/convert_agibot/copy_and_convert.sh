#!/bin/bash
export PYTHONWARNINGS="ignore:The video decoding and encoding capabilities of torchvision are deprecated:UserWarning"
source /home/xavierzeng/workspace/miniconda3/bin/activate
conda activate rldf2lerobot

set -Eeuo pipefail
shopt -s nullglob

# task_id 列表
# task_ids=("511" "504" ...) 
task_ids=("362")

# 定义源路径和目标路径
source_path="/home/xavierzeng/workspace/mnt/nas_data/temp-data/Agibot_data_raw/observations"
destination_path="/home/xavierzeng/workspace/mnt/data/agibot/observations"

for task_id in "${task_ids[@]}"; do
	# 构建源路径和目标路径
	src_dir="$source_path/$task_id"
	dest_dir="$destination_path/$task_id"

	if [[ -d "$src_dir" ]]; then
		echo "Copying from $src_dir to $dest_dir"

		# 创建目标目录
		mkdir -p "$dest_dir"

		# 在源目录下解压所有 tar 文件到目标目录
		for tar_file in "$src_dir"/*.tar; do
			echo "Extracting $tar_file..."
			tar -xf "$tar_file" -C "$dest_dir"
			# rm -f "$tar_file"
		done

		# 调用转换脚本
		pushd /home/xavierzeng/workspace/code/lerobot/lerobot/data_convert_scripts/convert_agibot > /dev/null
		python convert_agibot_to_so3_lerobot.py \
			--src_path /home/xavierzeng/workspace/mnt/data/agibot \
			--task_id "$task_id" \
			--tgt_path /home/xavierzeng/workspace/mnt/nas_data/lerobot_datasets/agibot_dataset
		popd > /dev/null

		# 删除目标目录（释放空间）
		rm -rf "$dest_dir"

		echo "Task $task_id completed."
	else
		echo "Source directory $src_dir does not exist."
	fi
done

echo "All tasks completed."