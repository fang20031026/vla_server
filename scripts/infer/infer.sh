export CUDA_VISIBLE_DEVICES=0 
export CUDA_HOME=your_cuda_path
export CONDA_PREFIX=your_conda_prefix
export CONDA_ENV=your_conda_env

BASE_DIR=your_checkpoint_base_dir
JOB_NAME=your_job_name
MODEL_DIR=your_checkpoint_step

source $CONDA_PREFIX
conda activate $CONDA_ENV

CHECKPOINT_DIR="${BASE_DIR}/${JOB_NAME}/${MODEL_DIR}"

echo $CHECKPOINT_DIR

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
cd "$REPO_ROOT"
python serving/serve_policy.py \
    --checkpoint=${CHECKPOINT_DIR} \
    --attn_implementation="eager" \
    --port=8000 \
    --torch_dtype="bfloat16"
