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

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"

source "$REPO_ROOT/scripts/common/conda.sh"
conda_activate_env
PYTHON_BIN="${PYTHON_BIN:-${CONDA_PREFIX}/bin/python}"

if [[ ! -x "$PYTHON_BIN" ]]; then
    echo "错误：Python 不存在或不可执行：$PYTHON_BIN" >&2
    exit 1
fi

if ! "$PYTHON_BIN" -c "import torch" >/dev/null 2>&1; then
    echo "错误：当前 Python 环境无法导入 torch：$PYTHON_BIN" >&2
    echo "请确认 CONDA_BASE/CONDA_ENV 指向安装了 PyTorch 的推理环境。" >&2
    exit 1
fi

if [[ "$ENCODER_DEVICE" == cuda* ]] && \
   ! "$PYTHON_BIN" -c "import torch, sys; sys.exit(0 if torch.cuda.is_available() else 1)" >/dev/null 2>&1; then
    echo "错误：当前 Python 环境检测不到可用 CUDA：$PYTHON_BIN" >&2
    exit 1
fi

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
