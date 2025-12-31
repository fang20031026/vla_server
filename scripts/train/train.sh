#!/bin/bash
# Train a model with the specified config.
#
# Usage:
#   bash scripts/train/train.sh -c <path> [-n N] [-r CKPT] [-- extra_args...]
#
# Options:
#   -c, --config                  Config file path (required)
#   -n, --nproc_per_node          Number of GPUs per node (default: 1)
#   -r, --resume_from_checkpoint  Resume from checkpoint (latest or path)
#
# Examples:
#   bash scripts/train/train.sh -c configs/train_example/example_pi05.yaml
#   bash scripts/train/train.sh -c configs/train_example/example_pi05.yaml -n 4
#   bash scripts/train/train.sh -c configs/train_example/example_pi05.yaml -r latest
#   bash scripts/train/train.sh -c configs/train_example/example_pi05.yaml -- --max_steps 10000

set -euo pipefail

# export HF_HOME=your_hf_cache_path # default ~/.cache/huggingface
export CUDA_HOME=/usr/local/cuda-12.4
# Optional
# export WANDB_API_KEY=your_wandb_api_key
# export WANDB_DIR=your_wandb_dir
# export WANDB_PROJECT=your_project_name
# ksyun
# export https_proxy=http://10.5.0.191:6666 
# sh -c 'echo "11.255.255.16 wandb.ai" >> /etc/hosts'
# sh -c 'echo "11.255.255.16 api.wandb.ai" >> /etc/hosts'

MASTER_ADDR=${MASTER_ADDR:-"127.0.0.1"}
MASTER_PORT=${MASTER_PORT:-$(shuf -i 20001-29999 -n 1)}
NNODES=${WORLD_SIZE:-1}

# Defaults
CONFIG_PATH=""
NPROC_PER_NODE=1
RESUME_CKPT=""
EXTRA_ARGS=()

# Parse named arguments
while [[ $# -gt 0 ]]; do
  case $1 in
    -c|--config)                 CONFIG_PATH="$2"; shift 2 ;;
    -n|--nproc_per_node)         NPROC_PER_NODE="$2"; shift 2 ;;
    -r|--resume_from_checkpoint) RESUME_CKPT="$2"; shift 2 ;;
    --) shift; EXTRA_ARGS=("$@"); break ;;
    *) echo "Unknown argument: $1" >&2; exit 1 ;;
  esac
done

[[ -z "$CONFIG_PATH" ]] && { echo "Error: --config is required" >&2; exit 1; }

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
cd "$REPO_ROOT"

set --
source "$REPO_ROOT/scripts/common/conda.sh"
conda_activate_env

if [ ! -f "$CONFIG_PATH" ]; then
  echo "Config file not found: $CONFIG_PATH" >&2
  exit 1
fi

CMD_ARGS=(--config_path "$CONFIG_PATH")
if [ -n "$RESUME_CKPT" ]; then
  CMD_ARGS+=(--resume_from_checkpoint "$RESUME_CKPT")
fi
if [ ${#EXTRA_ARGS[@]} -gt 0 ]; then
  CMD_ARGS+=("${EXTRA_ARGS[@]}")
fi

echo "=========================================="
echo "Train Model"
echo "=========================================="
echo "Config:          $CONFIG_PATH"
echo "nproc_per_node:  $NPROC_PER_NODE"
if [ -n "$RESUME_CKPT" ]; then
  echo "resume_ckpt:     $RESUME_CKPT"
fi
if [ ${#EXTRA_ARGS[@]} -gt 0 ]; then
  echo "extra_args:      ${EXTRA_ARGS[*]}"
fi
echo "=========================================="
echo ""

torchrun \
  --nproc_per_node=${NPROC_PER_NODE} \
  --master_addr=${MASTER_ADDR} \
  --master_port=${MASTER_PORT} \
  main.py \
  "${CMD_ARGS[@]}"
