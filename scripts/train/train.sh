export HF_HOME=/kpfs-regular/xavier/cache/hf
export CUDA_HOME=/usr/local/cuda-12.4
#export NCCL_DEBUG=INFO
export PYTHONWARNINGS="ignore:The video decoding and encoding capabilities of torchvision are deprecated:UserWarning"
export WANDB_DIR=/kpfs-regular/xavier/wandb

source /kpfs-regular/xavier/miniconda3/bin/activate debug

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
cd "$REPO_ROOT"

accelerate launch \
  --config_file configs/runtime/node_config.yaml \
  vla/trainer/train.py\
  --config_path /kpfs-regular/xavier/code/debug/vla/configs/train/example.yaml \
  # --resume 
  