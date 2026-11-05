#!/usr/bin/env bash
# Direct joint-checkpoint loading; existing inference scripts are unchanged.
set -euo pipefail
#==========================  马克笔  ==========================
# : "${CHECKPOINT_DIR:=/mnt/nfs_share/temp-data/frank_data/ckpt/multibot_v2/marker/marker_stageB_attention_unfrozen/checkpoint-40000}"
# : "${CHECKPOINT_DIR:=/mnt/nfs_share/temp-data/frank_data/ckpt/multibot_v2/marker/marker_stageB_attention_frozen_dev/checkpoint-40000}"
# : "${CHECKPOINT_DIR:=/mnt/nfs_share/temp-data/frank_data/ckpt/multibot_v2/marker/marker_stageB_mean_unfrozen/checkpoint-40000}"
# : "${CHECKPOINT_DIR:=/mnt/nfs_share/temp-data/frank_data/ckpt/multibot_v2/marker/marker_stageB_mean_frozen_dev/checkpoint-40000}"
# : "${CHECKPOINT_DIR:=/mnt/nfs_share/temp-data/frank_data/ckpt/multibot_v2/marker/marker_stageB_nocontra/checkpoint-40000}"
# : "${CHECKPOINT_DIR:=/mnt/nfs_share/temp-data/frank_data/ckpt/multibot_v2/marker/marker_stageB_nopredict/checkpoint-40000}"
# : "${CHECKPOINT_DIR:=/mnt/nfs_share/temp-data/frank_data/ckpt/multibot_v2/marker/marker_stageB_16/checkpoint-40000}"



#==========================  哑铃  ==========================
# : "${CHECKPOINT_DIR:=/mnt/nfs_share/temp-data/frank_data/ckpt/multibot_v2/load_dumbel_plates/load_dumbel_plates_stageB_attention_unfrozen/checkpoint-40000}"
# : "${CHECKPOINT_DIR:=/mnt/nfs_share/temp-data/frank_data/ckpt/multibot_v2/load_dumbel_plates/dumbel_stageB_onlyright/checkpoint-40000}"

#==========================  盲盒  ==========================
# : "${CHECKPOINT_DIR:=/mnt/nfs_share/temp-data/frank_data/ckpt/multibot_v2/box/box_stageB_noprogress/checkpoint-15000}"
# : "${CHECKPOINT_DIR:=/mnt/nfs_share/temp-data/frank_data/ckpt/multibot_v2/box/box_stageB_allcamera/checkpoint-10000}"
# : "${CHECKPOINT_DIR:=/mnt/nfs_share/temp-data/frank_data/ckpt/multibot_v2/box/pi05/box_stageB_allcamera_fix/checkpoint-8000}"
: "${CHECKPOINT_DIR:=/mnt/nfs_share/temp-data/frank_data/ckpt/multibot_v2/box/box_noprogress_1104/checkpoint-6000}"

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
