#!/bin/bash
# Encoder-only WebSocket inference: observation images -> QFAE latents.
set -euo pipefail

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda-12.4}"

ENCODER_DIR="${ENCODER_DIR:-/kpfs-intern/frank/robot-learning-framework-aug-siglip-qfae/examples/checkpoints/pi05_share_vision_twobot_full_10pairs/twobot_joint_full_10pairs_fix/checkpoint-10000/qfae_encoder}"
ENCODER_DEVICE="${ENCODER_DEVICE:-cuda}"
HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-8000}"
WARMUP_ITERATIONS="${WARMUP_ITERATIONS:-3}"
PYTHON_BIN="${PYTHON_BIN:-python}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"

if [[ ! -f "$ENCODER_DIR/model.safetensors" || ! -f "$ENCODER_DIR/vision_tower.safetensors" ]]; then
    echo "错误：encoder产物不完整：$ENCODER_DIR" >&2
    exit 1
fi

echo "=========================================="
echo "Encoder-only WebSocket推理"
echo "=========================================="
echo "Encoder: $ENCODER_DIR"
echo "设备:    $ENCODER_DEVICE"
echo "监听:    $HOST:$PORT"
echo "Python:  $PYTHON_BIN"
echo "=========================================="

cd "$REPO_ROOT"
PYTHONPATH="$REPO_ROOT:${PYTHONPATH:-}" exec "$PYTHON_BIN"     scripts/infer/infer_qfae_encoder.py     --encoder-checkpoint "$ENCODER_DIR"     --device "$ENCODER_DEVICE"     --host "$HOST"     --port "$PORT"     --warmup-iterations "$WARMUP_ITERATIONS"     "$@"
