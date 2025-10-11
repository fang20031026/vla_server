export CUDA_VISIBLE_DEVICES=0
export CUDA_HOME=/home/apps/cuda-12.4
export CONDA_PREFIX=/home/hlzeng/miniconda3/bin/activate
export CONDA_ENV=vla-new

BASE_DIR="/perception/xavier/checkpoints"
JOB_NAME="RDT_VQ"
MODEL_DIR=""

source $CONDA_PREFIX
conda activate $CONDA_ENV

CHECKPOINT_DIR="${BASE_DIR}/${JOB_NAME}/${MODEL_DIR}"

echo $CHECKPOINT_DIR

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
cd "$REPO_ROOT"
python serving/serve_policy.py \
    --checkpoint=${CHECKPOINT_DIR} \
    --port=8002
