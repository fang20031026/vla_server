#!/usr/bin/env bash
# Direct joint-checkpoint loading; existing inference scripts are unchanged.
set -euo pipefail
: "${CHECKPOINT_DIR:?Set CHECKPOINT_DIR to a pi05_share_vision_v2 checkpoint-N directory}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
if [[ -z "${PYTHON_BIN:-}" ]]; then
    source "$REPO_ROOT/scripts/common/conda.sh"
    conda_activate_env
    PYTHON_BIN=python
fi
cd "$REPO_ROOT"
export PYTHONPATH="$REPO_ROOT${PYTHONPATH:+:$PYTHONPATH}"
exec "$PYTHON_BIN" -m src.serving.serve_stageb_v2 \
    --checkpoint "$CHECKPOINT_DIR" \
    --port "${PORT:-8000}" \
    --device "${DEVICE:-cuda:0}" \
    --encoder-device "${ENCODER_DEVICE:-cuda:0}" \
    --dataset-name "${DATASET_NAME:-astribot}" \
    --attn-implementation "${ATTN_IMPLEMENTATION:-eager}" \
    --denoise-num-steps "${DENOISE_NUM_STEPS:-5}" \
    --qfae-max-uses "${QFAE_MAX_USES:-2}" \
    --qfae-stats-every "${QFAE_STATS_EVERY:-100}" \
    "$@"
