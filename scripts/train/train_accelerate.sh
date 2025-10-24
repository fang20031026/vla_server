#!/bin/bash
export HF_HOME=your_hf_cache_path
export CUDA_HOME=your_cuda_path
export PYTHONWARNINGS="ignore:The video decoding and encoding capabilities of torchvision are deprecated:UserWarning"
export WANDB_API_KEY=your_wandb_api_key
export WANDB_DIR=your_wandb_dir

export CONDA_PREFIX=your_conda_prefix
export CONDA_ENV=your_conda_env

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
cd "$REPO_ROOT"

#use in ks
apt install -y gettext
envsubst < configs/runtime/distribution.yaml > /root/node_config.yaml
cat /root/node_config.yaml
sh -c 'echo "11.255.255.16 wandb.ai" >> /etc/hosts'
sh -c 'echo "11.255.255.16 api.wandb.ai" >> /etc/hosts'

CONFIG_NAME="$1"
if [ -z "$CONFIG_NAME" ]; then
  echo "用法: $0 <config_name> [--resume_from_checkpoint latest|/path/to/ckpt ...]" >&2
  exit 1
fi
CONFIG_PATH="configs/train/${CONFIG_NAME}.yaml"

if [ ! -f "$CONFIG_PATH" ]; then
  echo "配置文件不存在: $CONFIG_PATH" >&2
  exit 1
fi

shift
EXTRA_ARGS=("$@")

set --
source "$CONDA_PREFIX"
conda activate "$CONDA_ENV"


accelerate launch \
  --config_file /root/node_config.yaml \
  main.py \
  --config_path "$CONFIG_PATH" \
  $RESUME_ARG