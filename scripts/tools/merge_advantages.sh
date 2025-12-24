#!/bin/bash
# Merge pre-computed advantages from datasets to generate statistics
# This script reads advantage values from parquet files without recomputing them
export CUDA_VISIBLE_DEVICES=0
export CUDA_HOME=/usr/local/cuda-12.4
export CONDA_PREFIX=/kpfs-regular/xavier/miniconda3/bin/activate
export CONDA_ENV=vla_new

source $CONDA_PREFIX
conda activate $CONDA_ENV
# Configuration
CONFIG_NAME="$1"
CONFIG_PATH="configs/train_ksy/${CONFIG_NAME}.yaml"
OUTPUT_DIR="/kpfs-regular/xavier/norm/pi05_fold_clothes_1223_cfg_70"  # Leave empty to use normalization_base_path from config

# Get script directory and repository root
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
cd "$REPO_ROOT"

# Build command
CMD="python tools/merge_advantages.py --config_path $CONFIG_PATH"

if [ -n "$OUTPUT_DIR" ]; then
  CMD="$CMD --output_dir $OUTPUT_DIR"
fi

# Print configuration
echo "=========================================="
echo "Merge Advantages Statistics"
echo "=========================================="
echo "Config: $CONFIG_PATH"
if [ -n "$OUTPUT_DIR" ]; then
  echo "Output: $OUTPUT_DIR"
else
  echo "Output: (from config normalization_base_path)"
fi
echo "=========================================="
echo ""

# Run the command
echo "Running: $CMD"
echo ""
eval $CMD

echo ""
echo "=========================================="
echo "Done!"
echo "=========================================="
