#!/bin/bash

# ============================================================================
# Convert Old LeRobot Format to v2.0 Batch Script
# ============================================================================

set -e  # Exit on error

# ============================================================================
# Configuration
# ============================================================================

# Base directories
BASE_INPUT_DIR="/home/xavierzeng/workspace/data/lerobot_datasets"
BASE_OUTPUT_DIR="/home/xavierzeng/workspace/data/lerobot_datasets/lerobot_datasets_v20"

# Conversion settings
FPS=15
ROBOT_TYPE="Galaxea-R1"
# IMAGE_SIZE is no longer needed - videos are copied directly without resizing
MAX_EPISODES=""  # Set to "--max-episodes N" to limit episodes (for testing)

# Parallel processing settings
MAX_PARALLEL_JOBS=1  # Number of datasets to process in parallel

# ============================================================================
# Dataset List
# ============================================================================
# Format: "input_subdir:output_name"
# Example: "Clean_The_Mirror_20250731_012/Clean_The_Mirror_20250731_012:clean_mirror_v20"

DATASETS=(
    "Clean_The_Mirror_20250731_012/Clean_The_Mirror_20250731_012:clean_mirror_v20"
    # Add more datasets here
    # "Another_Dataset/Another_Dataset:another_v20"
)

# ============================================================================
# Script Setup
# ============================================================================

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
CONVERTER_SCRIPT="${PROJECT_ROOT}/tools/convert_old_lerobot_to_v20.py"

# Activate conda environment
source /home/xavierzeng/workspace/miniconda3/bin/activate robot_learning

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

# ============================================================================
# Helper Functions
# ============================================================================

log_info() {
    echo -e "${BLUE}[$(date +'%Y-%m-%d %H:%M:%S')]${NC} [INFO] $1"
}

log_success() {
    echo -e "${GREEN}[$(date +'%Y-%m-%d %H:%M:%S')]${NC} [SUCCESS] $1"
}

log_warning() {
    echo -e "${YELLOW}[$(date +'%Y-%m-%d %H:%M:%S')]${NC} [WARNING] $1"
}

log_error() {
    echo -e "${RED}[$(date +'%Y-%m-%d %H:%M:%S')]${NC} [ERROR] $1"
}

convert_dataset() {
    local dataset_spec=$1

    # Parse dataset specification
    IFS=':' read -r input_subdir output_name <<< "${dataset_spec}"

    local input_path="${BASE_INPUT_DIR}/${input_subdir}"
    local output_path="${BASE_OUTPUT_DIR}"

    log_info "Processing: ${input_subdir}"
    log_info "Output Dataset: ${output_name}"
    log_info "=========================================="

    # Check if input exists
    if [[ ! -d "${input_path}" ]]; then
        log_error "Input directory not found: ${input_path}"
        return 1
    fi

    # Don't create output directory - let Python script handle it
    # The LeRobotDataset.create() will create the directory with exist_ok=False

    # Run conversion
    log_info "Running conversion..."

    python3 "${CONVERTER_SCRIPT}" \
        --input-path "${input_path}" \
        --output-path "${output_path}" \
        --dataset-name "${output_name}" \
        --fps ${FPS} \
        --robot-type "${ROBOT_TYPE}" \
        ${MAX_EPISODES}

    if [[ $? -eq 0 ]]; then
        log_success "Completed: ${input_subdir}"
        return 0
    else
        log_error "Failed: ${input_subdir}"
        return 1
    fi
}

# ============================================================================
# Main Execution
# ============================================================================

main() {
    log_info "=========================================="
    log_info "Old LeRobot to v2.0 Batch Converter"
    log_info "=========================================="
    log_info "Base Input Directory: ${BASE_INPUT_DIR}"
    log_info "Base Output Directory: ${BASE_OUTPUT_DIR}"
    log_info "Number of Datasets: ${#DATASETS[@]}"
    log_info "Max Parallel Jobs: ${MAX_PARALLEL_JOBS}"
    log_info "=========================================="

    # Check if converter script exists
    if [[ ! -f "${CONVERTER_SCRIPT}" ]]; then
        log_error "Converter script not found: ${CONVERTER_SCRIPT}"
        exit 1
    fi

    # Process datasets
    if [[ ${MAX_PARALLEL_JOBS} -gt 1 ]]; then
        log_info "Processing datasets in parallel (max ${MAX_PARALLEL_JOBS} jobs)..."
        log_info "=========================================="

        # Use xargs for parallel processing
        printf '%s\n' "${DATASETS[@]}" | xargs -P "${MAX_PARALLEL_JOBS}" -I {} bash -c "$(declare -f convert_dataset log_info log_success log_error log_warning); convert_dataset '{}'"
    else
        log_info "Processing datasets sequentially..."
        log_info "=========================================="

        for dataset_spec in "${DATASETS[@]}"; do
            convert_dataset "${dataset_spec}"
            echo
        done
    fi

    log_info "=========================================="
    log_success "All conversions completed!"
    log_info "=========================================="
}

# Run main function
main "$@"
