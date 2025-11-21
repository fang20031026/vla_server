#!/usr/bin/env bash
set -euo pipefail

export HF_HOME=/kpfs-regular/xavier/cache/hf
SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
PROJECT_ROOT=$(cd "${SCRIPT_DIR}/../.." && pwd)

CHECKPOINT_DIR=${CHECKPOINT_DIR:-/kpfs-regular/xavier/code/checkpoints/wallx_flow_iros_popcorn/checkpoint-40000}
CONFIG_PATH=${CONFIG_PATH:-/kpfs-regular/xavier/code/vla/configs/train/example_wallxfast.yaml}
ATTN_IMPL=${ATTN_IMPL:-eager}
TORCH_DTYPE=${TORCH_DTYPE:-bfloat16}
REQUESTED_SAMPLES=${REQUESTED_SAMPLES:-1000}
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
