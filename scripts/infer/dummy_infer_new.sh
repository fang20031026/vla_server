#!/usr/bin/env bash
set -euo pipefail

export HF_HOME=/kpfs-regular/xavier/.cache/huggingface

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
PROJECT_ROOT=$(cd "${SCRIPT_DIR}/../.." && pwd)

source "$PROJECT_ROOT/scripts/common/conda.sh"
conda_activate_env

# Configuration parameters (can be overridden via environment variables)
CHECKPOINT_DIR=${CHECKPOINT_DIR:-/kpfs-regular/xavier/code/checkpoints/pi05star/pi05star_fold_clothes_0113_70_rtc/checkpoint-50000}
CONFIG_PATH=${CONFIG_PATH:-/kpfs-regular/xavier/code/robot-learning-framework/configs/train_ksy/pi05star/pi05star_fold_clothes_0113_70_rtc.yaml}
ATTN_IMPL=${ATTN_IMPL:-eager}
TORCH_DTYPE=${TORCH_DTYPE:-bfloat16}
DENOISE_NUM_STEPS=${DENOISE_NUM_STEPS:-10}
CFG_BETA=${CFG_BETA:-1.0}
RTC_DELAY=${RTC_DELAY:-3}
NUM_TRAJECTORIES=${NUM_TRAJECTORIES:-2}
SAMPLE_STRIDE=${SAMPLE_STRIDE:-16}
COMPARE_STEPS=${COMPARE_STEPS:-32}
OUTPUT_DIR=${OUTPUT_DIR:-./dummy_infer_results}
OUTPUT_FORMAT=${OUTPUT_FORMAT:-png}
SEED=${SEED:-42}
EXTRA_ARGS=("$@")

cd "$PROJECT_ROOT"

python "${SCRIPT_DIR}/dummy_infer_new.py" \
  --checkpoint-dir "${CHECKPOINT_DIR}" \
  ${CONFIG_PATH:+--config-path "${CONFIG_PATH}"} \
  --attn-implementation "${ATTN_IMPL}" \
  --torch-dtype "${TORCH_DTYPE}" \
  --denoise-num-steps "${DENOISE_NUM_STEPS}" \
  --cfg-beta "${CFG_BETA}" \
  --rtc-delay "${RTC_DELAY}" \
  --num-trajectories "${NUM_TRAJECTORIES}" \
  --sample-stride "${SAMPLE_STRIDE}" \
  --compare-steps "${COMPARE_STEPS}" \
  --output-dir "${OUTPUT_DIR}" \
  --output-format "${OUTPUT_FORMAT}" \
  --seed "${SEED}" \
  "${EXTRA_ARGS[@]}"
