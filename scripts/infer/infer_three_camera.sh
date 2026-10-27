#!/usr/bin/env bash
# 三路相机推理快速启动脚本
# 使用你的特定 checkpoint

set -euo pipefail

CHECKPOINT_DIR="/mnt/nfs_share/temp-data/frank_data/ckpt/multibot_v2/load_dumbel_plates_stageB_attention_unfrozen/checkpoint-25000"

echo "======================================================================"
echo "三路相机 Stage-B v2 推理服务"
echo "======================================================================"
echo ""
echo "Checkpoint: $CHECKPOINT_DIR"
echo ""
echo "预期配置:"
echo "  - 相机数量: 3 (head, left_wrist, right_wrist)"
echo "  - Latent Shape: (96, 1152)"
echo "  - 编码器: StageBV2EncoderMultiCam"
echo ""
echo "======================================================================"
echo ""

# 验证配置
echo "步骤 1/2: 验证配置..."
bash scripts/infer/verify_three_camera_config.sh "$CHECKPOINT_DIR"

echo ""
echo "步骤 2/2: 启动服务器..."
echo ""

# 导出环境变量并启动
export CHECKPOINT_DIR
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export PORT="${PORT:-8000}"

exec bash scripts/infer/infer_stageb_v2.sh "$@"
