#!/bin/bash

export CUDA_VISIBLE_DEVICES=0
export CUDA_HOME=/usr/local/cuda-12.4
export CONDA_PREFIX=/kpfs-regular/xavier/miniconda3/bin/activate
export CONDA_ENV=vla_new
export HF_TOKEN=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

BASE_DIR=/kpfs-regular/xavier/code/checkpoints/pi06_value
JOB_NAME=pi06value_fold_clothes_1225
MODEL_DIR=checkpoint-30000
CONFIG_NAME="$1"
CONFIG_PATH="configs/train_ksy/${CONFIG_NAME}.yaml"
OUTPUT_DIR="/kpfs-regular/xavier/code/value_videos/pi06value_fold_clothes_1225_30000" 
NUM_TRAJECTORIES=2
FPS=30


source $CONDA_PREFIX
conda activate $CONDA_ENV

CHECKPOINT_DIR="${BASE_DIR}/${JOB_NAME}/${MODEL_DIR}"

echo "Checkpoint: ${CHECKPOINT_DIR}"
echo "Generating value prediction videos..."

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
cd "$REPO_ROOT"

python tools/visualize_value_predictions.py \
    --checkpoint_dir="${CHECKPOINT_DIR}" \
    --config_path="${CONFIG_PATH}" \
    --output_dir="${OUTPUT_DIR}" \
    --num_trajectories=${NUM_TRAJECTORIES} \
    --fps=${FPS} \
    --use-expectation

echo "Done! Videos saved to /kpfs-regular/xavier/code/value_video"
