export CUDA_VISIBLE_DEVICES=0 
export CUDA_HOME=/usr/local/cuda-12.4
export CONDA_PREFIX=/kpfs-regular/xavier/miniconda3/bin/activate
export CONDA_ENV=vla_new

BASE_DIR=/kpfs-regular/xavier/code/checkpoints
JOB_NAME=example_pi0
MODEL_DIR=checkpoint-100
DATASET_NAME=astribot
CFG_BETA=1.5
PORT=8000
ATTN_IMPLEMENTATION=eager
TORCH_DTYPE=bfloat16
SERVER_TYPE=sync # async

source $CONDA_PREFIX
conda activate $CONDA_ENV

CHECKPOINT_DIR="${BASE_DIR}/${JOB_NAME}/${MODEL_DIR}"
echo $CHECKPOINT_DIR

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
cd "$REPO_ROOT"

python src/serving/serve_policy.py \
    --checkpoint=${CHECKPOINT_DIR} \
    --attn_implementation="${ATTN_IMPLEMENTATION}" \
    --port=${PORT} \
    --torch_dtype="${TORCH_DTYPE}" \
    --dataset_name="${DATASET_NAME}" \
    --cfg_beta=${CFG_BETA} \
    --server_type="${SERVER_TYPE}"