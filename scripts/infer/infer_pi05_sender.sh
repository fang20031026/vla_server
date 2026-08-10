#!/bin/bash
# A 侧（发送端）推理：原生 pi05 + QFAE encoder 并行分支
#
# A 用自己的原生 pi05 控制自身动作，同时复用同一次 SigLIP forward，
# 由 QFAE encoder 把三路相机压成 48x1152 latents，随 actions 一起返回给
# A 的 client，再由 client 转发给 B。
#
# Encoder 在后台线程与去噪循环并行（实测 6.4ms vs 80ms），耗时被完全隐藏；
# encoder 出错或超时时 latents 为 None，actions 照常输出，不影响 A 自身动作。
#
# 对照：B 侧（接收端）用 scripts/infer/infer_pi05_qfae.sh，不传 encoder。

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda-12.4}"

# ==================== 模型配置 ====================
# A 自己的原生 pi05（不是 stage B / joint）
CHECKPOINT_DIR="${CHECKPOINT_DIR:-/kpfs-intern/frank/robot-learning-framework-aug-siglip-qfae/examples/checkpoints/pi05/blind_box_pi05/checkpoint-10000}"
# 从 joint checkpoint 导出的 encoder（只含 QueryEncoder 权重）
ENCODER_DIR="${ENCODER_DIR:-/kpfs-intern/frank/robot-learning-framework-aug-siglip-qfae/examples/checkpoints/pi05_share_vision_twobot_full_10pairs/twobot_joint_full_10pairs_fix/checkpoint-10000/qfae_encoder}"

# 训练仓库路径（包含 siglip_qfae 模块定义）
TRAINING_REPO="${TRAINING_REPO:-/kpfs-intern/frank/robot-learning-framework-aug-siglip-qfae}"
export TRAINING_REPO  # 导出给 Python 代码读取

# ==================== 推理参数 ====================
DATASET_NAME="${DATASET_NAME:-astribot}"
CFG_BETA="${CFG_BETA:-1.5}"
DENOISE_NUM_STEPS="${DENOISE_NUM_STEPS:-10}"
RTC_DELAY="${RTC_DELAY:-0}"
PORT="${PORT:-8000}"
ATTN_IMPLEMENTATION="${ATTN_IMPLEMENTATION:-eager}"
TORCH_DTYPE="${TORCH_DTYPE:-bfloat16}"
# sync：观测整包直达 policy，latents 随 actions 一起返回，最简单。
# async 经共享内存中转，回传 latents 需要额外的输出缓冲区，尚未实现。
SERVER_TYPE="${SERVER_TYPE:-sync}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
source "$REPO_ROOT/scripts/common/conda.sh"
conda_activate_env

echo "=========================================="
echo "A 侧推理（发送端）：Pi05 + QFAE Encoder"
echo "=========================================="
echo "Pi05 模型:  $CHECKPOINT_DIR"
echo "Encoder:    $ENCODER_DIR"
echo "端口:       $PORT"
echo "服务类型:   $SERVER_TYPE"
echo "去噪步数:   $DENOISE_NUM_STEPS"
echo "=========================================="

cd "$REPO_ROOT"

PYTHONPATH="$REPO_ROOT:${PYTHONPATH:-}" python src/serving/serve_policy.py \
    --checkpoint="${CHECKPOINT_DIR}" \
    --encoder_checkpoint="${ENCODER_DIR}" \
    --attn_implementation="${ATTN_IMPLEMENTATION}" \
    --port=${PORT} \
    --torch_dtype="${TORCH_DTYPE}" \
    --dataset_name="${DATASET_NAME}" \
    --cfg_beta=${CFG_BETA} \
    --denoise_num_steps=${DENOISE_NUM_STEPS} \
    --rtc_delay=${RTC_DELAY} \
    --server_type="${SERVER_TYPE}"
