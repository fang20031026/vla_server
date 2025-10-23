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

# # if use in ks and multiple nodes, you need to install gettext and modify the node_config.yaml file
# apt install -y gettext
# envsubst < configs/runtime/distribution.yaml > /root/node_config.yaml
# sh -c 'echo "11.255.255.16 wandb.ai" >> /etc/hosts'
# sh -c 'echo "11.255.255.16 api.wandb.ai" >> /etc/hosts'

CONFIG_NAME=${1:-your_config_name}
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

# # if use in ks
# accelerate launch \
#   --config_file /root/node_config.yaml \
#   main.py \
#   --config_path "$CONFIG_PATH" \
#   $RESUME_ARG
