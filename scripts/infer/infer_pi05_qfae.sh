#!/bin/bash
# Pi05-QFAE 推理脚本
# 支持注入外部视角 latent 的推理服务

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda-12.4}"

# ==================== 模型配置 ====================
# Pi05-QFAE 模型路径
CHECKPOINT_DIR="${CHECKPOINT_DIR:-/mnt/nfs_share/temp-data/frank_data/ckpt/blind_box_joint/checkpoint-10000}"
# CHECKPOINT_DIR="${CHECKPOINT_DIR:-/mnt/nfs_share/temp-data/frank_data/ckpt/checkpoint-10000}"


# ==================== 推理参数 ====================
DATASET_NAME="${DATASET_NAME:-astribot}"
CFG_BETA="${CFG_BETA:-1.5}"
DENOISE_NUM_STEPS="${DENOISE_NUM_STEPS:-5}"
RTC_DELAY="${RTC_DELAY:-0}"
PORT="${PORT:-8000}"
ATTN_IMPLEMENTATION="${ATTN_IMPLEMENTATION:-eager}"
TORCH_DTYPE="${TORCH_DTYPE:-bfloat16}"
SERVER_TYPE="${SERVER_TYPE:-async}"  # sync 或 async
QFAE_MAX_USES="${QFAE_MAX_USES:-1}"
QFAE_STATS_EVERY="${QFAE_STATS_EVERY:-100}"
# Fallback only: serve_policy.py first reads checkpoint config.json.
QFAE_NUM_LATENTS="${QFAE_NUM_LATENTS:-48}"
QFAE_LATENT_DIM="${QFAE_LATENT_DIM:-1152}"
QFAE_LOG_EACH_INFERENCE="${QFAE_LOG_EACH_INFERENCE:-1}"
# async 服务端经共享内存在两进程间中转观测，缓冲区是定长的，
# 需显式开启才会为 latents 分配空间并转发。sync 直接整包传递，此开关无作用。
# tyro 为 bool 字段生成的是成对开关（--use-qfae-latents / --no-use-qfae-latents），
# 不接受 --use_qfae_latents=True 这种赋值写法。
USE_QFAE_LATENTS="${USE_QFAE_LATENTS:-1}"
if [ "$USE_QFAE_LATENTS" = "1" ]; then
    QFAE_FLAG="--use-qfae-latents"
else
    QFAE_FLAG="--no-use-qfae-latents"
fi

if [ "$QFAE_LOG_EACH_INFERENCE" = "1" ]; then
    QFAE_LOG_FLAG="--qfae-log-each-inference"
else
    QFAE_LOG_FLAG="--no-qfae-log-each-inference"
fi

# ==================== QFAE Latent 配置 ====================
# clientB 在每次观测中重复最近收到的 latent；服务端按 generation 限制
# 同一份 latent 最多真正进入 QFAE 模型 QFAE_MAX_USES 次。
# latents shape 优先从 checkpoint config 读取；读不到时使用上面的 fallback。

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
source "$REPO_ROOT/scripts/common/conda.sh"
conda_activate_env

echo "=========================================="
echo "Pi05-QFAE 推理服务启动"
echo "=========================================="
echo "模型路径: $CHECKPOINT_DIR"
echo "端口: $PORT"
echo "服务类型: $SERVER_TYPE"
echo "CFG Beta: $CFG_BETA"
echo "去噪步数: $DENOISE_NUM_STEPS"
echo "同一 latent 最大消费次数: $QFAE_MAX_USES"
echo "QFAE fallback shape: ${QFAE_NUM_LATENTS} x ${QFAE_LATENT_DIM}"
echo "=========================================="

cd "$REPO_ROOT"

PYTHONPATH="$REPO_ROOT:${PYTHONPATH:-}" python src/serving/serve_policy.py \
    --checkpoint="${CHECKPOINT_DIR}" \
    --attn_implementation="${ATTN_IMPLEMENTATION}" \
    --port=${PORT} \
    --torch_dtype="${TORCH_DTYPE}" \
    --dataset_name="${DATASET_NAME}" \
    --cfg_beta=${CFG_BETA} \
    --denoise_num_steps=${DENOISE_NUM_STEPS} \
    --rtc_delay=${RTC_DELAY} \
    --server_type="${SERVER_TYPE}" \
    --qfae-max-uses=${QFAE_MAX_USES} \
    --qfae-stats-every=${QFAE_STATS_EVERY} \
    --qfae-num-latents-fallback=${QFAE_NUM_LATENTS} \
    --qfae-latent-dim-fallback=${QFAE_LATENT_DIM} \
    ${QFAE_FLAG} \
    ${QFAE_LOG_FLAG}
