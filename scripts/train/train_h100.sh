#!/bin/bash

# export HF_HOME=/perception/xavier/cache/hf
export CUDA_HOME=/home/apps/cuda-12.4
# export NCCL_DEBUG=INFO
export PYTHONWARNINGS="ignore:The video decoding and encoding capabilities of torchvision are deprecated:UserWarning"
export WANDB_API_KEY=bd0811ac3e7bca9e697c08948cc360cd5f3ec570
export WANDB_DIR=/home/hlzeng/workspace/wandb

export CONDA_PREFIX=/home/hlzeng/miniconda3/bin/activate
export CONDA_ENV=vla-new
# export CONDA_ENV=ds

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
cd "$REPO_ROOT"

#use in ks
# apt install -y gettext
# envsubst < configs/runtime/distribution.yaml > /root/node_config.yaml
# sh -c 'echo "11.255.255.16 wandb.ai" >> /etc/hosts'
# sh -c 'echo "11.255.255.16 api.wandb.ai" >> /etc/hosts'

CONFIG_NAME=${1:-H100_debug}
CONFIG_PATH="configs/train/${CONFIG_NAME}.yaml"

if [ ! -f "$CONFIG_PATH" ]; then
  echo "配置文件不存在: $CONFIG_PATH" >&2
  exit 1
fi

RESUME_FLAG="${2:-}"
RESUME_ARG=""
if [ -n "$RESUME_FLAG" ]; then
  RESUME_ARG="--resume_from_checkpoint $RESUME_FLAG"
fi

set --
source "$CONDA_PREFIX"
conda activate "$CONDA_ENV"

accelerate launch \
  --config_file configs/runtime/node_config.yaml \
  main.py \
  --config_path "$CONFIG_PATH" \
  $RESUME_ARG
