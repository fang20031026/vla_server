export CUDA_VISIBLE_DEVICES=0 
export CUDA_HOME=/usr/local/cuda-12.4
export CONDA_PREFIX=/kpfs-regular/xavier/miniconda3/bin/activate
export CONDA_ENV=vla_new

BASE_DIR=/kpfs-regular/xavier/code/checkpoints
JOB_NAME=pi06_value_popcorn_opendoor_testspeed
MODEL_DIR=checkpoint-50000
source $CONDA_PREFIX
conda activate $CONDA_ENV

CHECKPOINT_DIR="${BASE_DIR}/${JOB_NAME}/${MODEL_DIR}"

echo $CHECKPOINT_DIR

python compute_advantages.py \
    --checkpoint_dir=${CHECKPOINT_DIR} \
    --config_path="/kpfs-regular/xavier/code/vla/configs/train_ksy/pi06_value_popcorn_opendoor.yaml"