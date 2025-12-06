#!/bin/bash

export CUDA_VISIBLE_DEVICES=0
export CUDA_HOME=/usr/local/cuda-12.4
export CONDA_PREFIX=/kpfs-regular/xavier/miniconda3/bin/activate
export CONDA_ENV=vla_new
export HF_TOKEN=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

BASE_DIR=/kpfs-regular/xavier/code/checkpoints
JOB_NAME=pi06value_jinma_resume
MODEL_DIR=checkpoint-100000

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
    --config_path="configs/train_ksy/pi06value_jinma_resume.yaml" \
    --output_dir="/kpfs-regular/xavier/code/value_videos/jinma_abnorm" \
    --num_trajectories=2 \
    --fps=30 \
    --use-expectation

echo "Done! Videos saved to /kpfs-regular/xavier/code/value_video"
