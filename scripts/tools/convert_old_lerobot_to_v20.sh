#!/bin/bash

# ============================================================================
# Convert Old LeRobot Format to v2.0 Batch Script
# ============================================================================

set -e  # Exit on error

# ============================================================================
# Configuration
# ============================================================================

# Base directories
BASE_INPUT_DIR="/kpfs-regular/share_space/data/crossembodied_lerobot/Galaxea-Open-World-Dataset_lerobot/lerobot"
BASE_OUTPUT_DIR="/kpfs-regular/share_space/data/crossembodied_lerobot/galaxea"

# Temporary extraction directory
EXTRACT_DIR="${BASE_INPUT_DIR}/extracted"

# Conversion settings
FPS=15
ROBOT_TYPE="Galaxea-R1"
# IMAGE_SIZE is no longer needed - videos are copied directly without resizing
MAX_EPISODES=""  # Set to "--max-episodes N" to limit episodes (for testing)

# Parallel processing settings
MAX_PARALLEL_JOBS=1  # Number of datasets to process in parallel

# Auto-extract tar.gz files before conversion
AUTO_EXTRACT=true  # Set to false to skip extraction

# Auto-cleanup extracted files after conversion
AUTO_CLEANUP=true  # Set to false to keep extracted files

# ============================================================================
# Dataset List (tar.gz files to convert)
# ============================================================================
# Format: "tarfile_name" (without .tar.gz extension)
# The output dataset name will be the same as the tar file name
# Leave empty to process ALL tar.gz files in BASE_INPUT_DIR

DATASETS=(
    # Leave empty to auto-discover and process ALL tar.gz files in BASE_INPUT_DIR
    # Or add specific dataset names (without .tar.gz extension) to process only those
    # Example:
    # "Arrange_Fruits_20250819_011"
    # "Boil_The_Water_20250714_006"
    "Put_The_Items_Into_The_Storage_Box_20250929_002_007"
)

# ============================================================================
# Script Setup
# ============================================================================

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
CONVERTER_SCRIPT="${PROJECT_ROOT}/tools/convert_old_lerobot_to_v20.py"

# Activate conda environment
export CONDA_PREFIX=/kpfs-regular/xavier/miniconda3/bin/activate
export CONDA_ENV=vla_new
source $CONDA_PREFIX
conda activate $CONDA_ENV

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

extract_tar() {
    local tar_name=$1
    local tar_file="${BASE_INPUT_DIR}/${tar_name}.tar.gz"
    local extract_path="${EXTRACT_DIR}/${tar_name}"

    # Check if already extracted
    if [[ -d "${extract_path}" ]]; then
        log_info "Already extracted: ${tar_name}"
        return 0
    fi

    # Check if tar file exists
    if [[ ! -f "${tar_file}" ]]; then
        log_error "Tar file not found: ${tar_file}"
        return 1
    fi

    log_info "Extracting: ${tar_name}"
    mkdir -p "${EXTRACT_DIR}"

    tar -xzf "${tar_file}" -C "${EXTRACT_DIR}"

    if [[ $? -eq 0 ]]; then
        log_success "Extracted: ${tar_name}"
        return 0
    else
        log_error "Failed to extract: ${tar_name}"
        return 1
    fi
}

cleanup_extracted() {
    local dataset_name=$1
    local extract_path="${EXTRACT_DIR}/${dataset_name}"

    if [[ "${AUTO_CLEANUP}" != "true" ]]; then
        return 0
    fi

    if [[ ! -d "${extract_path}" ]]; then
        return 0
    fi

    log_info "Cleaning up extracted files: ${dataset_name}"
    rm -rf "${extract_path}"

    if [[ $? -eq 0 ]]; then
        log_success "Cleaned up: ${dataset_name}"
        return 0
    else
        log_warning "Failed to cleanup: ${dataset_name}"
        return 1
    fi
}

convert_dataset() {
    local dataset_name=$1

    # Extract if needed
    if [[ "${AUTO_EXTRACT}" == "true" ]]; then
        extract_tar "${dataset_name}"
        if [[ $? -ne 0 ]]; then
            return 1
        fi
    fi

    # Find the dataset directory (could be directly under extracted/ or nested)
    local input_path="${EXTRACT_DIR}/${dataset_name}"

    # Check if the dataset is nested (e.g., extracted/DatasetName/DatasetName)
    if [[ -d "${input_path}/${dataset_name}" ]]; then
        input_path="${input_path}/${dataset_name}"
    fi

    log_info "Processing: ${dataset_name}"
    log_info "Input Path: ${input_path}"
    log_info "Output Dataset: ${dataset_name}"
    log_info "=========================================="

    # Check if input exists
    if [[ ! -d "${input_path}" ]]; then
        log_error "Input directory not found: ${input_path}"
        return 1
    fi

    # Run conversion
    log_info "Running conversion..."

    python3 "${CONVERTER_SCRIPT}" \
        --input-path "${input_path}" \
        --output-path "${BASE_OUTPUT_DIR}" \
        --dataset-name "${dataset_name}" \
        --fps ${FPS} \
        --robot-type "${ROBOT_TYPE}" \
        ${MAX_EPISODES}

    if [[ $? -eq 0 ]]; then
        log_success "Completed: ${dataset_name}"

        # Cleanup extracted files after successful conversion
        cleanup_extracted "${dataset_name}"

        return 0
    else
        log_error "Failed: ${dataset_name}"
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
    log_info "Extract Directory: ${EXTRACT_DIR}"
    log_info "Auto Extract: ${AUTO_EXTRACT}"
    log_info "Auto Cleanup: ${AUTO_CLEANUP}"
    log_info "Max Parallel Jobs: ${MAX_PARALLEL_JOBS}"
    log_info "=========================================="

    # Check if converter script exists
    if [[ ! -f "${CONVERTER_SCRIPT}" ]]; then
        log_error "Converter script not found: ${CONVERTER_SCRIPT}"
        exit 1
    fi

    # Build dataset list
    local datasets_to_process=()

    if [[ ${#DATASETS[@]} -eq 0 ]]; then
        log_info "No datasets specified. Auto-discovering all tar.gz files..."

        # Find all tar.gz files and extract dataset names
        while IFS= read -r tar_file; do
            dataset_name=$(basename "${tar_file}" .tar.gz)
            datasets_to_process+=("${dataset_name}")
        done < <(find "${BASE_INPUT_DIR}" -maxdepth 1 -name "*.tar.gz" -type f | sort)

        log_info "Found ${#datasets_to_process[@]} datasets to process"
    else
        log_info "Processing specified datasets..."
        datasets_to_process=("${DATASETS[@]}")
    fi

    if [[ ${#datasets_to_process[@]} -eq 0 ]]; then
        log_error "No datasets to process!"
        exit 1
    fi

    log_info "Number of Datasets: ${#datasets_to_process[@]}"
    log_info "=========================================="

    # Create output directory
    mkdir -p "${BASE_OUTPUT_DIR}"

    # Process datasets
    if [[ ${MAX_PARALLEL_JOBS} -gt 1 ]]; then
        log_info "Processing datasets in parallel (max ${MAX_PARALLEL_JOBS} jobs)..."
        log_info "=========================================="

        # Export necessary variables and functions for parallel processing
        export BASE_INPUT_DIR
        export BASE_OUTPUT_DIR
        export EXTRACT_DIR
        export CONVERTER_SCRIPT
        export FPS
        export ROBOT_TYPE
        export MAX_EPISODES
        export AUTO_EXTRACT
        export AUTO_CLEANUP
        export RED GREEN YELLOW BLUE NC

        # Export functions
        export -f convert_dataset
        export -f extract_tar
        export -f cleanup_extracted
        export -f log_info
        export -f log_success
        export -f log_error
        export -f log_warning

        # Use xargs for parallel processing
        printf '%s\n' "${datasets_to_process[@]}" | xargs -P "${MAX_PARALLEL_JOBS}" -I {} bash -c 'convert_dataset "$@"' _ {}
    else
        log_info "Processing datasets sequentially..."
        log_info "=========================================="

        local count=0
        local total=${#datasets_to_process[@]}

        for dataset_name in "${datasets_to_process[@]}"; do
            count=$((count + 1))
            log_info "[$count/$total] Starting: ${dataset_name}"
            convert_dataset "${dataset_name}"
            echo
        done
    fi

    log_info "=========================================="
    log_success "All conversions completed!"
    log_info "=========================================="

    # Final cleanup: remove the entire extracted directory if empty or if all conversions succeeded
    if [[ "${AUTO_CLEANUP}" == "true" && -d "${EXTRACT_DIR}" ]]; then
        log_info "Performing final cleanup of extraction directory..."
        # Check if directory is empty or only contains hidden files
        if [[ -z "$(ls -A "${EXTRACT_DIR}" 2>/dev/null)" ]]; then
            rmdir "${EXTRACT_DIR}" 2>/dev/null && log_success "Removed empty extraction directory"
        else
            log_warning "Extraction directory not empty (some datasets may have failed). Skipping removal."
            log_info "Remaining files in ${EXTRACT_DIR}:"
            ls -1 "${EXTRACT_DIR}" | head -10
        fi
    fi
}

# Run main function
main "$@"
