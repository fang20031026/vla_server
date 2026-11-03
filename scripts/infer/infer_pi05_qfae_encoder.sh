#!/bin/bash
# Pi05-QFAE + independent SigLIP/QFAE encoder.
# The action pipeline consumes peer latents while the encoder pipeline emits
# local visual latents. Both pipelines process the latest observation independently.

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda-12.4}"

# ==================== Model configuration ====================

# =================== 叠被子+装箱子 ====================
# CHECKPOINT_DIR="${CHECKPOINT_DIR:-/mnt/nfs_share/temp-data/frank_data/ckpt/fold_quilt/fold_quilt_stageB_allcamera_displacement/checkpoint-40000}"
# =================== 叠被子+装箱子+关箱子 ====================
# CHECKPOINT_DIR="${CHECKPOINT_DIR:-/mnt/nfs_share/temp-data/frank_data/ckpt/fold_quilt/fold_quilt_stageB_allcamera_displacement_close_box/checkpoint-40000}"

CHECKPOINT_DIR="${CHECKPOINT_DIR:-/mnt/nfs_share/temp-data/frank_data/ckpt/multibot_v2/refrigerator/twobot_refrigerator_stageB_stereo_stand/checkpoint-40000}"
# CHECKPOINT_DIR="${CHECKPOINT_DIR:-/mnt/nfs_share/temp-data/frank_data/ckpt/build_box/mask_head_interval/checkpoint-40000}"
# CHECKPOINT_DIR="${CHECKPOINT_DIR:-/mnt/nfs_share/temp-data/frank_data/ckpt/build_box/checkpoint-40000}"





# Camera count and latent shape are resolved from this export's config.json.
ENCODER_DIR="${ENCODER_DIR:-${CHECKPOINT_DIR}/qfae_encoder}"
# ENCODER_DIR="${ENCODER_DIR:-/mnt/nfs_share/temp-data/frank_data/ckpt/load_dumbbel_plates/19/checkpoint-2000/qfae_encoder}"
ENCODER_DEVICE="${ENCODER_DEVICE:-cuda}"

# ==================== Inference configuration ====================
DATASET_NAME="${DATASET_NAME:-astribot}"
CFG_BETA="${CFG_BETA:-1.5}"
DENOISE_NUM_STEPS="${DENOISE_NUM_STEPS:-5}"
RTC_DELAY="${RTC_DELAY:-0}"
PORT="${PORT:-8000}"
ATTN_IMPLEMENTATION="${ATTN_IMPLEMENTATION:-eager}"
TORCH_DTYPE="${TORCH_DTYPE:-bfloat16}"
PYTHON_BIN="${PYTHON_BIN:-python}"
SERVER_TYPE="${SERVER_TYPE:-async}"
QFAE_MAX_USES="${QFAE_MAX_USES:-2}"
QFAE_STATS_EVERY="${QFAE_STATS_EVERY:-100}"
# Fallback only: serve_policy.py first reads encoder/checkpoint config.json.
QFAE_NUM_LATENTS="${QFAE_NUM_LATENTS:-16}"
# QFAE_NUM_LATENTS="${QFAE_NUM_LATENTS:-160}"
QFAE_LATENT_DIM="${QFAE_LATENT_DIM:-1152}"
QFAE_LOG_EACH_INFERENCE="${QFAE_LOG_EACH_INFERENCE:-1}"
BASE_DISP_MAX_USES="${BASE_DISP_MAX_USES:-5}"

if [[ "$QFAE_LOG_EACH_INFERENCE" == "1" ]]; then
    QFAE_LOG_FLAG="--qfae-log-each-inference"
else
    QFAE_LOG_FLAG="--no-qfae-log-each-inference"
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
source "$REPO_ROOT/scripts/common/conda.sh"
conda_activate_env

if [[ "$SERVER_TYPE" != "async" ]]; then
    echo "Error: Pi05-QFAE + encoder requires SERVER_TYPE=async" >&2
    exit 1
fi

if [[ ! -f "$ENCODER_DIR/vision_tower.safetensors" ]]; then
    echo "Error: $ENCODER_DIR is missing vision_tower.safetensors" >&2
    echo "Export a self-contained SigLIP + QFAE encoder from the joint checkpoint." >&2
    exit 1
fi

echo "=========================================="
echo "Pi05-QFAE + QFAE Encoder"
echo "=========================================="
echo "Action model:   $CHECKPOINT_DIR"
echo "Encoder:        $ENCODER_DIR"
echo "Encoder device: $ENCODER_DEVICE"
echo "Port:           $PORT"
echo "Denoise steps:  $DENOISE_NUM_STEPS"
echo "QFAE max uses:  $QFAE_MAX_USES"
echo "QFAE fallback:  ${QFAE_NUM_LATENTS} x ${QFAE_LATENT_DIM}"
echo "Base disp uses: $BASE_DISP_MAX_USES"
echo "=========================================="

cd "$REPO_ROOT"

PYTHONPATH="$REPO_ROOT:${PYTHONPATH:-}" "$PYTHON_BIN" src/serving/serve_policy.py \
    --checkpoint="${CHECKPOINT_DIR}" \
    --encoder_checkpoint="${ENCODER_DIR}" \
    --encoder_device="${ENCODER_DEVICE}" \
    --attn_implementation="${ATTN_IMPLEMENTATION}" \
    --port="${PORT}" \
    --torch_dtype="${TORCH_DTYPE}" \
    --dataset_name="${DATASET_NAME}" \
    --cfg_beta="${CFG_BETA}" \
    --denoise_num_steps="${DENOISE_NUM_STEPS}" \
    --rtc_delay="${RTC_DELAY}" \
    --server_type="${SERVER_TYPE}" \
    --qfae-max-uses="${QFAE_MAX_USES}" \
    --qfae-stats-every="${QFAE_STATS_EVERY}" \
    --qfae-num-latents-fallback="${QFAE_NUM_LATENTS}" \
    --qfae-latent-dim-fallback="${QFAE_LATENT_DIM}" \
    --use-qfae-latents \
    --base-disp-max-uses="${BASE_DISP_MAX_USES}" \
    ${QFAE_LOG_FLAG}
