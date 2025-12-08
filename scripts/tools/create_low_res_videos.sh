#!/bin/bash
export HF_HOME=/kpfs-regular/xavier/.cache/huggingface
export https_proxy=http://10.5.0.191:6666

export CUDA_VISIBLE_DEVICES=0
export CUDA_HOME=/usr/local/cuda-12.4
export CONDA_PREFIX=/kpfs-regular/xavier/miniconda3/bin/activate
export CONDA_ENV=vla_new

source $CONDA_PREFIX
conda activate $CONDA_ENV

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
cd "$REPO_ROOT"

CONFIG_NAME="$1"
CONFIG_PATH="configs/train_ksy/${CONFIG_NAME}.yaml"

if [ ! -f "$CONFIG_PATH" ]; then
  echo "配置文件不存在: $CONFIG_PATH" >&2
  exit 1
fi

# Default resolution is 224x224, can be overridden with arguments
HEIGHT="${2:-224}"
WIDTH="${3:-224}"

echo "Processing datasets from config: $CONFIG_PATH"
echo "Target resolution: ${WIDTH}x${HEIGHT}"
echo ""

python tools/create_low_res_videos.py \
    --config="${CONFIG_PATH}" \
    --height="${HEIGHT}" \
    --width="${WIDTH}"
