#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
PROJECT_ROOT=$(cd "${SCRIPT_DIR}/../.." && pwd)

CONFIG_PATH=${CONFIG_PATH:-${PROJECT_ROOT}/configs/train/wallx_iros_popcorn_debug.yaml}
CHECKPOINT_DIR=${CHECKPOINT_DIR:-/kpfs-regular/xavier/code/checkpoints/pi05_iros_popcorn_cosine/checkpoint-30000}
ATTN_IMPL=${ATTN_IMPL:-eager}
TORCH_DTYPE=${TORCH_DTYPE:-bfloat16}
REQUESTED_SAMPLES=${REQUESTED_SAMPLES:-100}
BATCH_SIZE=${BATCH_SIZE:-1}
NUM_WORKERS=${NUM_WORKERS:-0}
EXTRA_ARGS=("$@")

python "${SCRIPT_DIR}/dummy_inference.py" \
  --config-path "${CONFIG_PATH}" \
  --checkpoint-dir "${CHECKPOINT_DIR}" \
  --attn-implementation "${ATTN_IMPL}" \
  --torch-dtype "${TORCH_DTYPE}" \
  --requested-samples "${REQUESTED_SAMPLES}" \
  --dataloader-batch-size "${BATCH_SIZE}" \
  --dataloader-num-workers "${NUM_WORKERS}" \
  "${EXTRA_ARGS[@]}"
