#!/bin/bash
export HF_HOME=your_hf_cache_path
export CUDA_HOME=your_cuda_path
export PYTHONWARNINGS="ignore:The video decoding and encoding capabilities of torchvision are deprecated:UserWarning"
export WANDB_API_KEY=your_wandb_api_key
export WANDB_DIR=your_wandb_dir
export WANDB_PROJECT=your_project_name

export CONDA_PREFIX=your_conda_prefix
export CONDA_ENV=your_conda_env

export NPROC_PER_NODE=1
MASTER_ADDR=${MASTER_ADDR:-"127.0.0.1"}
MASTER_PORT=${MASTER_PORT:-$(shuf -i 20001-29999 -n 1)}
NNODES=${WORLD_SIZE:-1}

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
cd "$REPO_ROOT"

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

torchrun \
  --nproc_per_node=${NPROC_PER_NODE} \
  --master_addr=${MASTER_ADDR} \
  --master_port=${MASTER_PORT} \
  main.py \
  --config_path "$CONFIG_PATH" \
  ${EXTRA_ARGS[@]}
