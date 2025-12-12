#!/bin/bash
# Script to visualize advantages from dataset

export CUDA_VISIBLE_DEVICES=0
export CUDA_HOME=/usr/local/cuda-12.4
export CONDA_PREFIX=/kpfs-regular/xavier/miniconda3/bin/activate
export CONDA_ENV=vla_new

source $CONDA_PREFIX
conda activate $CONDA_ENV

# Parse command line arguments
if [ "$#" -lt 1 ]; then
    echo "Usage: $0 <config_name> [output_dir] [num_trajectories] [episode_indices...]"
    echo ""
    echo "Examples:"
    echo "  $0 pi06value_base                                    # Visualize 5 random episodes"
    echo "  $0 pi06value_base ./my_videos                        # Custom output directory"
    echo "  $0 pi06value_base ./my_videos 10                     # Visualize 10 random episodes"
    echo "  $0 pi06value_base ./my_videos 0 0 5 10 15            # Specific episodes: 0, 5, 10, 15"
    exit 1
fi

CONFIG_NAME="$1"
CONFIG_PATH="configs/train_ksy/${CONFIG_NAME}.yaml"

# Default output directory
OUTPUT_DIR="${2:-/kpfs-regular/xavier/code/advantage_videos}"

# Default number of trajectories
NUM_TRAJECTORIES="${3:-2}"

# Get script directory and repository root
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
cd "$REPO_ROOT"

echo "Config: $CONFIG_PATH"
echo "Output directory: $OUTPUT_DIR"

# Check if specific episode indices are provided
if [ "$#" -gt 3 ]; then
    # Episode indices provided as additional arguments
    EPISODE_INDICES=""
    shift 3  # Skip first 3 arguments (script, config, output_dir, num_trajectories)
    for ep in "$@"; do
        EPISODE_INDICES="$EPISODE_INDICES $ep"
    done

    echo "Visualizing specific episodes: $EPISODE_INDICES"

    python tools/visualize_advantages.py \
        --config_path="${CONFIG_PATH}" \
        --output_dir="${OUTPUT_DIR}" \
        --episode_indices $EPISODE_INDICES \
        --fps 10
else
    # Use random sampling
    echo "Visualizing $NUM_TRAJECTORIES random trajectories"

    python tools/visualize_advantages.py \
        --config_path="${CONFIG_PATH}" \
        --output_dir="${OUTPUT_DIR}" \
        --num_trajectories=${NUM_TRAJECTORIES} \
        --fps 10
fi

echo ""
echo "Done! Videos saved to ${OUTPUT_DIR}"
