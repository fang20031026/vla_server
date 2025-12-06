export CUDA_VISIBLE_DEVICES=0 
export CUDA_HOME=/usr/local/cuda-12.4
export CONDA_PREFIX=/kpfs-regular/xavier/miniconda3/bin/activate
export CONDA_ENV=vla_new

BASE_DIR=/kpfs-regular/xavier/code/checkpoints
JOB_NAME=pi06value_playblock
MODEL_DIR=checkpoint-100000
source $CONDA_PREFIX
conda activate $CONDA_ENV

CHECKPOINT_DIR="${BASE_DIR}/${JOB_NAME}/${MODEL_DIR}"

echo $CHECKPOINT_DIR

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
cd "$REPO_ROOT"

python tools/compute_advantages.py \
    --checkpoint_dir=${CHECKPOINT_DIR} \
    --config_path="configs/train_ksy/pi06value_playblock.yaml"