export CUDA_VISIBLE_DEVICES=0 
export CUDA_HOME=/usr/local/cuda-12.4
export CONDA_PREFIX=/kpfs-regular/xavier/miniconda3/bin/activate
export CONDA_ENV=vla_new

BASE_DIR=/kpfs-regular/xavier/code/checkpoints/pi06_value
JOB_NAME=pi06value_fold_clothes_1217
MODEL_DIR=checkpoint-10000
source $CONDA_PREFIX
conda activate $CONDA_ENV

CHECKPOINT_DIR="${BASE_DIR}/${JOB_NAME}/${MODEL_DIR}"
echo $CHECKPOINT_DIR

CONFIG_NAME="$1"
CONFIG_PATH="configs/train_ksy/${CONFIG_NAME}.yaml"
NUM_WORKERS=16
BATCH_SIZE=64


SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
cd "$REPO_ROOT"

python tools/compute_advantages.py \
    --checkpoint_dir=${CHECKPOINT_DIR} \
    --config_path="${CONFIG_PATH}" \
    --batch_size=${BATCH_SIZE} \
    --num_workers=${NUM_WORKERS}