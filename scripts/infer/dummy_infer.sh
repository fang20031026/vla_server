#!/usr/bin/env bash
set -euo pipefail

export HF_HOME=/kpfs-regular/xavier/.cache/huggingface
export CONDA_PREFIX=/kpfs-regular/xavier/miniconda3/bin/activate
export CONDA_ENV=vla_new
source $CONDA_PREFIX
conda activate $CONDA_ENV

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
PROJECT_ROOT=$(cd "${SCRIPT_DIR}/../.." && pwd)

CHECKPOINT_DIR=${CHECKPOINT_DIR:-/kpfs-regular/xavier/code/checkpoints/pi05/pi05_fold_clothes_coarse_1216/checkpoint-20000}
CONFIG_PATH=${CONFIG_PATH:-${PROJECT_ROOT}/configs/train_ksy/pi05_fold_clothes_coarse_1216.yaml}
ATTN_IMPL=${ATTN_IMPL:-eager}
TORCH_DTYPE=${TORCH_DTYPE:-bfloat16}
REQUESTED_SAMPLES=${REQUESTED_SAMPLES:-10}
BATCH_SIZE=${BATCH_SIZE:-1}
NUM_WORKERS=${NUM_WORKERS:-0}
EXTRA_ARGS=("$@")

python "${SCRIPT_DIR}/dummy_inference.py" \
  --checkpoint-dir "${CHECKPOINT_DIR}" \
  --config-path "${CONFIG_PATH}" \
  --attn-implementation "${ATTN_IMPL}" \
  --torch-dtype "${TORCH_DTYPE}" \
  --requested-samples "${REQUESTED_SAMPLES}" \
  --dataloader-batch-size "${BATCH_SIZE}" \
  --dataloader-num-workers "${NUM_WORKERS}" \
  "${EXTRA_ARGS[@]}"
