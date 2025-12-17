#!/bin/bash
#
# RLDS (Galaxea Open World Dataset) to LeRobot Conversion Script
# Converts TFRecord-based RLDS format to LeRobot dataset format
#

set -e  # Exit on error

# Get repository root directory
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
CONVERTER_SCRIPT="${REPO_ROOT}/tools/convert_rlds_galaxea_to_lerobot.py"

# ============================================================================
# Configuration
# ============================================================================

# Base directories
BASE_RLDS_DIR="/home/xavierzeng/workspace/mnt/nas_data/CrossEmbodied/Galaxea-Open-World-Dataset/rlds"
BASE_OUTPUT_DIR="/home/xavierzeng/workspace/data/lerobot_datasets"

# Conversion settings
FPS=15
ROBOT_TYPE="Galaxea-R1"
# VIDEO_ENCODING is enabled by default using libx264 (CPU encoder)
# Videos will be encoded immediately during episode save
NPROC=2
NTHREADS=2
MAX_EPISODES="--max-episodes 10"  # Set to "--max-episodes N" to limit episodes (for testing)

# Parallel processing settings
MAX_PARALLEL_JOBS=1  # Number of datasets to process in parallel

# ============================================================================
# Dataset List
# ============================================================================

# Format: "rlds_subdir:output_dataset_name"
# Each entry is a RLDS part directory and the corresponding LeRobot dataset name
DATASETS=(
    # "sample_r1_lite:galaxea_sample"
    # "part1_r1_lite:galaxea_part1"2
    # "part2_r1_lite:galaxea_part2"
    # "part3_r1_lite:galaxea_part3"
    # "part4_r1_lite:galaxea_part4"
)

# ============================================================================
# Helper Functions
# ============================================================================

log_info() {
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] [INFO] $1"
}

log_error() {
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] [ERROR] $1" >&2
}

log_success() {
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] [SUCCESS] $1"
}

# ============================================================================
# Main Processing Function
# ============================================================================

process_dataset() {
    local dataset_spec="$1"

    # Parse dataset specification (rlds_subdir:output_name)
    local rlds_subdir="${dataset_spec%%:*}"
    local output_name="${dataset_spec#*:}"

    local rlds_path="${BASE_RLDS_DIR}/${rlds_subdir}/1.0.0"
    local output_path="${BASE_OUTPUT_DIR}"

    log_info "=========================================="
    log_info "Processing: ${rlds_subdir}"
    log_info "Output Dataset: ${output_name}"
    log_info "=========================================="

    # Check if RLDS path exists
    if [[ ! -d "${rlds_path}" ]]; then
        log_error "RLDS path not found: ${rlds_path}"
        echo "FAIL:${dataset_spec}" >> "${TEMP_RESULT_FILE}" 2>/dev/null || true
        return 1
    fi

    # Check if converter script exists
    if [[ ! -f "${CONVERTER_SCRIPT}" ]]; then
        log_error "Converter script not found: ${CONVERTER_SCRIPT}"
        echo "FAIL:${dataset_spec}" >> "${TEMP_RESULT_FILE}" 2>/dev/null || true
        return 1
    fi

    # Create output directory
    mkdir -p "${output_path}"

    # Run conversion
    log_info "Running conversion..."

    python3 "${CONVERTER_SCRIPT}" \
        --rlds-path "${rlds_path}" \
        --output-path "${output_path}" \
        --dataset-name "${output_name}" \
        --fps ${FPS} \
        --robot-type "${ROBOT_TYPE}" \
        --nproc ${NPROC} \
        --nthreads ${NTHREADS} \
        ${MAX_EPISODES}

    if [[ $? -eq 0 ]]; then
        log_success "Completed: ${rlds_subdir}"
        echo "SUCCESS:${dataset_spec}" >> "${TEMP_RESULT_FILE}" 2>/dev/null || true
        return 0
    else
        log_error "Failed: ${rlds_subdir}"
        echo "FAIL:${dataset_spec}" >> "${TEMP_RESULT_FILE}" 2>/dev/null || true
        return 1
    fi
}

# ============================================================================
# Main Execution
# ============================================================================

main() {
    log_info "=========================================="
    log_info "RLDS (Galaxea) to LeRobot Batch Converter"
    log_info "=========================================="
    log_info "Base RLDS Directory: ${BASE_RLDS_DIR}"
    log_info "Base Output Directory: ${BASE_OUTPUT_DIR}"
    log_info "Number of Datasets: ${#DATASETS[@]}"
    log_info "Max Parallel Jobs: ${MAX_PARALLEL_JOBS}"
    log_info "=========================================="

    # Create base output directory
    mkdir -p "${BASE_OUTPUT_DIR}"

    # Track successes and failures
    declare -a SUCCESS_LIST
    declare -a FAILURE_LIST

    # Create temporary result file for parallel processing
    export TEMP_RESULT_FILE=$(mktemp)
    trap "rm -f ${TEMP_RESULT_FILE}" EXIT

    # Process datasets
    if [[ ${MAX_PARALLEL_JOBS} -gt 1 ]]; then
        log_info "Processing datasets in parallel (max ${MAX_PARALLEL_JOBS} jobs)..."

        # Use GNU parallel or xargs for parallel processing
        export -f process_dataset log_info log_error log_success
        export BASE_RLDS_DIR BASE_OUTPUT_DIR FPS ROBOT_TYPE VIDEO_ENCODING NPROC NTHREADS MAX_EPISODES CONVERTER_SCRIPT TEMP_RESULT_FILE

        # Process with limited parallelism
        printf '%s\n' "${DATASETS[@]}" | \
            xargs -I {} -P ${MAX_PARALLEL_JOBS} bash -c 'process_dataset "$@"' _ {}

        # Read results from temp file
        if [[ -f "${TEMP_RESULT_FILE}" ]]; then
            while IFS=: read -r status dataset_spec; do
                if [[ "${status}" == "SUCCESS" ]]; then
                    SUCCESS_LIST+=("${dataset_spec}")
                elif [[ "${status}" == "FAIL" ]]; then
                    FAILURE_LIST+=("${dataset_spec}")
                fi
            done < "${TEMP_RESULT_FILE}"
        fi

    else
        log_info "Processing datasets sequentially..."

        for dataset_spec in "${DATASETS[@]}"; do
            process_dataset "${dataset_spec}"

            if [[ $? -eq 0 ]]; then
                SUCCESS_LIST+=("${dataset_spec}")
            else
                FAILURE_LIST+=("${dataset_spec}")
            fi
        done
    fi

    # Print summary
    log_info "=========================================="
    log_info "Conversion Summary"
    log_info "=========================================="
    log_info "Total Datasets: ${#DATASETS[@]}"
    log_success "Successful: ${#SUCCESS_LIST[@]}"

    if [[ ${#SUCCESS_LIST[@]} -gt 0 ]]; then
        for dataset in "${SUCCESS_LIST[@]}"; do
            log_success "  ✓ ${dataset}"
        done
    fi

    if [[ ${#FAILURE_LIST[@]} -gt 0 ]]; then
        log_error "Failed: ${#FAILURE_LIST[@]}"
        for dataset in "${FAILURE_LIST[@]}"; do
            log_error "  ✗ ${dataset}"
        done
    fi

    log_info "=========================================="

    # Exit with error if any dataset failed
    if [[ ${#FAILURE_LIST[@]} -gt 0 ]]; then
        exit 1
    fi
}

# Run main function
main "$@"
