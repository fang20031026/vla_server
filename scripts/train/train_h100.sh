#!/bin/bash

# export HF_HOME=/kpfs-regular/xavier/cache/hf
export CUDA_HOME=/home/apps/cuda-12.4
# export NCCL_DEBUG=INFO
export PYTHONWARNINGS="ignore:The video decoding and encoding capabilities of torchvision are deprecated:UserWarning"
export WANDB_API_KEY=bd0811ac3e7bca9e697c08948cc360cd5f3ec570
export WANDB_DIR=/home/hlzeng/workspace/wandb

export CONDA_PREFIX=/home/hlzeng/miniconda3/bin/activate
export CONDA_ENV=vla-new

source $CONDA_PREFIX
conda activate $CONDA_ENV

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
cd "$REPO_ROOT"

accelerate launch \
  --config_file configs/runtime/node_config.yaml \
  vla/trainer/train.py\
  --config_path configs/train/H100_debug.yaml \
  # --resume_from_checkpoint 
