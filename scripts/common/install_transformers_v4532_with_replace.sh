#!/bin/bash
# Install transformers 4.53.2 and replace modified modules.
#
# Usage:
#   bash scripts/tools/install_transformers_v4532_with_replace.sh
#
# This script will:
#   1. Activate the conda environment
#   2. Install transformers==4.53.2
#   3. Copy modified modules from third_parts/transformers_replace to the installed package

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
cd "$REPO_ROOT"

# Activate conda environment
set --
source "$REPO_ROOT/scripts/common/conda.sh"
conda_activate_env

echo "=========================================="
echo "Install Transformers 4.53.2 with Replace"
echo "=========================================="
echo "Conda env: $CONDA_DEFAULT_ENV"
echo "Python:    $(which python)"
echo "=========================================="
echo ""

# Step 1: Install transformers 4.53.2
echo "[1/3] Installing transformers==4.53.2..."
pip install transformers==4.53.2

# Step 2: Get transformers installation path
TRANSFORMERS_PATH=$(python -c "import transformers; import os; print(os.path.dirname(transformers.__file__))")
echo "[2/3] Transformers installed at: $TRANSFORMERS_PATH"

# Step 3: Copy replace files
REPLACE_DIR="$REPO_ROOT/third_parts/transformers_replace"
if [ ! -d "$REPLACE_DIR" ]; then
  echo "Error: Replace directory not found: $REPLACE_DIR" >&2
  exit 1
fi

echo "[3/3] Copying modified modules..."

# Copy each model directory
for model_dir in "$REPLACE_DIR/models"/*; do
  if [ -d "$model_dir" ]; then
    model_name=$(basename "$model_dir")
    target_dir="$TRANSFORMERS_PATH/models/$model_name"

    if [ -d "$target_dir" ]; then
      echo "  Copying $model_name modules..."
      cp -v "$model_dir"/*.py "$target_dir/"
    else
      echo "  Warning: Target directory not found: $target_dir" >&2
    fi
  fi
done

echo ""
echo "=========================================="
echo "Installation completed successfully!"
echo "Transformers version: $(python -c 'import transformers; print(transformers.__version__)')"
echo "=========================================="
