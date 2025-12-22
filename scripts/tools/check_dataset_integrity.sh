export CONDA_PREFIX=/kpfs-regular/xavier/miniconda3/bin/activate
export CONDA_ENV=vla_new
source $CONDA_PREFIX
conda activate $CONDA_ENV

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
cd "$REPO_ROOT"

python tools/check_dataset_integrity.py \
    --config_path configs/train_ksy/pi06value_base_debug.yaml \
    --output error_log.txt