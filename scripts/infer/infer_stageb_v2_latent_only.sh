#!/usr/bin/env bash
set -euo pipefail

# : "${CHECKPOINT_DIR:=/mnt/nfs_share/temp-data/frank_data/ckpt/multibot_v2/box/pi05/box_stageB_allcamera_fix/checkpoint-8000}"
: "${CHECKPOINT_DIR:=/mnt/nfs_share/temp-data/frank_data/ckpt/multibot_v2/box/box_stageB_siglip_attention_alignment/checkpoint-6000}"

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
exec "$PYTHON_BIN" -m src.serving.serve_stageb_v2_latent_only \
    --checkpoint "$CHECKPOINT_DIR" \
    --port "${PORT:-9011}" \
    --encoder-device "${ENCODER_DEVICE:-cuda:0}" \
    "$@"
