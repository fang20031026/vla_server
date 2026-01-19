#!/bin/bash
# Visualize per-frame advantage values on trajectories.
#
# Usage:
#   bash scripts/tools/qwen3adv/visualize_value.sh -c <path> -d <dir> [-o DIR] [-n N] [-f FPS] [-e IDS]
#
# Options:
#   -c, --config           Config file path (required)
#   -d, --checkpoint_dir   Checkpoint directory (required)
#   -o, --output_dir       Output directory (optional)
#   -n, --num_trajectories Number of trajectories (default: 2)
#   -f, --fps              FPS (default: 30)
#   -e, --episode_indices  Comma-separated episode indices
#   -K, --head_camera_key  Head camera key
#   -a, --attn_implementation Attention implementation
#
# Example:
#   bash scripts/tools/qwen3adv/visualize_value.sh -c configs/train_example/example_qwen3adv.yaml -d /path/to/checkpoint

set -euo pipefail

export CUDA_VISIBLE_DEVICES=0

# Defaults
CONFIG_PATH=""
OUTPUT_DIR=""
NUM_TRAJECTORIES=2
FPS=30
EPISODE_INDICES=""
HEAD_CAMERA_KEY=""
CHECKPOINT_DIR=""
ATTN_IMPLEMENTATION="flash_attention_2"

# Parse named arguments
while [[ $# -gt 0 ]]; do
  case $1 in
    -c|--config)           CONFIG_PATH="$2"; shift 2 ;;
    -o|--output_dir)       OUTPUT_DIR="$2"; shift 2 ;;
    -n|--num_trajectories) NUM_TRAJECTORIES="$2"; shift 2 ;;
    -f|--fps)              FPS="$2"; shift 2 ;;
    -e|--episode_indices)  EPISODE_INDICES="$2"; shift 2 ;;
    -K|--head_camera_key)  HEAD_CAMERA_KEY="$2"; shift 2 ;;
    -d|--checkpoint_dir)   CHECKPOINT_DIR="$2"; shift 2 ;;
    -a|--attn_implementation) ATTN_IMPLEMENTATION="$2"; shift 2 ;;
    *) echo "Unknown argument: $1" >&2; exit 1 ;;
  esac
done

[[ -z "$CONFIG_PATH" ]] && { echo "Error: --config is required" >&2; exit 1; }
[[ -z "$CHECKPOINT_DIR" ]] && { echo "Error: --checkpoint_dir is required" >&2; exit 1; }

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../../.." && pwd)"
cd "$REPO_ROOT"

source "$REPO_ROOT/scripts/common/conda.sh"
conda_activate_env "robot_learning_dev"

if [ ! -f "$CONFIG_PATH" ]; then
  echo "Config file not found: $CONFIG_PATH" >&2
  exit 1
fi

echo "=========================================="
echo "Visualize Advantage Values (Qwen3Adv)"
echo "=========================================="
echo "Config:          $CONFIG_PATH"
echo "checkpoint_dir:  $CHECKPOINT_DIR"
if [ -n "$OUTPUT_DIR" ]; then
  echo "output_dir:      $OUTPUT_DIR"
else
  echo "output_dir:      (default: ./advantage_visualizations)"
fi
echo "num_trajectories:$NUM_TRAJECTORIES"
echo "fps:             $FPS"
echo "attn_impl:       $ATTN_IMPLEMENTATION"
if [ -n "$EPISODE_INDICES" ]; then
  echo "episode_indices: $EPISODE_INDICES"
fi
echo "=========================================="
echo ""

CMD=(python tools/qwen3adv/visualize_value.py
  --config_path "$CONFIG_PATH"
  --checkpoint_dir "$CHECKPOINT_DIR"
  --num_trajectories "$NUM_TRAJECTORIES"
  --fps "$FPS"
  --attn_implementation "$ATTN_IMPLEMENTATION"
)

if [ -n "$OUTPUT_DIR" ]; then
  CMD+=(--output_dir "$OUTPUT_DIR")
fi
if [ -n "$HEAD_CAMERA_KEY" ]; then
  CMD+=(--head_camera_key "$HEAD_CAMERA_KEY")
fi
if [ -n "$EPISODE_INDICES" ]; then
  IFS=',' read -r -a EPISODES <<< "$EPISODE_INDICES"
  CMD+=(--episode_indices "${EPISODES[@]}")
fi

"${CMD[@]}"
