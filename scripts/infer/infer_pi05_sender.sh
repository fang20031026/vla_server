#!/bin/bash
# A 侧（发送端）推理：原生 Pi0.5 + 独立 SigLIP/QFAE pipeline
#
# Pi0.5 与 latent encoder 各自拥有一套冻结的 SigLIP 权重，并分别消费同一个
# latest-only 观测槽。latent 生成后走独立 WebSocket 立即返回 client，不再等待
# action 完成，因此两条 pipeline 可以按各自速度处理最新帧。
#
# 两条 pipeline 使用不同 CUDA stream；实际重叠程度取决于 GPU 资源竞争。
# Encoder 单帧失败只会丢弃该帧 latent，Pi0.5 action 不受影响。
#
# 对照：B 侧（接收端）用 scripts/infer/infer_pi05_qfae.sh，不传 encoder。

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda-12.4}"

# ==================== 模型配置 ====================
# A 自己的原生 pi05（不是 stage B / joint）
CHECKPOINT_DIR="${CHECKPOINT_DIR:-/kpfs-intern/frank/robot-learning-framework-aug-siglip-qfae/examples/checkpoints/pi05/blind_box_pi05_sender/checkpoint-6000}"
# joint checkpoint 自动导出的自包含 SigLIP + QFAE 权重
ENCODER_DIR="${ENCODER_DIR:-/kpfs-intern/frank/robot-learning-framework-aug-siglip-qfae/examples/checkpoints/pi05_share_vision_twobot_full_10pairs/twobot_joint_full_10pairs_fix/checkpoint-10000/qfae_encoder}"
ENCODER_DEVICE="${ENCODER_DEVICE:-cuda}"


# ==================== 推理参数 ====================
DATASET_NAME="${DATASET_NAME:-astribot}"
CFG_BETA="${CFG_BETA:-1.5}"
DENOISE_NUM_STEPS="${DENOISE_NUM_STEPS:-10}"
RTC_DELAY="${RTC_DELAY:-0}"
PORT="${PORT:-8000}"
ATTN_IMPLEMENTATION="${ATTN_IMPLEMENTATION:-eager}"
TORCH_DTYPE="${TORCH_DTYPE:-bfloat16}"
PYTHON_BIN="${PYTHON_BIN:-python}"
# 独立视觉编码 pipeline 只支持 async server。
SERVER_TYPE="${SERVER_TYPE:-async}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
source "$REPO_ROOT/scripts/common/conda.sh"
conda_activate_env

if [[ "$SERVER_TYPE" != "async" ]]; then
    echo "错误：独立 SigLIP/QFAE pipeline 只支持 SERVER_TYPE=async" >&2
    exit 1
fi

if [[ ! -f "$ENCODER_DIR/vision_tower.safetensors" ]]; then
    echo "错误：$ENCODER_DIR 不是自包含视觉编码器产物。" >&2
    echo "请从完整 joint checkpoint 重新运行 export_qfae_encoder.py；旧产物只含 QFAE，缺少 SigLIP 权重。" >&2
    exit 1
fi

echo "=========================================="
echo "A 侧推理（发送端）：Pi05 + QFAE Encoder"
echo "=========================================="
echo "Pi05 模型:  $CHECKPOINT_DIR"
echo "Encoder:    $ENCODER_DIR"
echo "Encoder设备: $ENCODER_DEVICE"
echo "端口:       $PORT"
echo "服务类型:   $SERVER_TYPE"
echo "去噪步数:   $DENOISE_NUM_STEPS"
echo "=========================================="

cd "$REPO_ROOT"

PYTHONPATH="$REPO_ROOT:${PYTHONPATH:-}" "$PYTHON_BIN" src/serving/serve_policy.py \
    --checkpoint="${CHECKPOINT_DIR}" \
    --encoder_checkpoint="${ENCODER_DIR}" \
    --encoder_device="${ENCODER_DEVICE}" \
    --attn_implementation="${ATTN_IMPLEMENTATION}" \
    --port=${PORT} \
    --torch_dtype="${TORCH_DTYPE}" \
    --dataset_name="${DATASET_NAME}" \
    --cfg_beta=${CFG_BETA} \
    --denoise_num_steps=${DENOISE_NUM_STEPS} \
    --rtc_delay=${RTC_DELAY} \
    --server_type="${SERVER_TYPE}"
