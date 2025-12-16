#!/bin/bash
#
# Batch HDF5 to LeRobot Conversion Script
# Supports multi-directory processing with parallel conversion
#
export HDF5_USE_FILE_LOCKING=FALSE
set -e  # Exit on error

# Get repository root directory
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
CONVERTER_SCRIPT="${REPO_ROOT}/tools/convert_hdf5_to_lerobot.py"

# ============================================================================
# Configuration
# ============================================================================

# Base directories
BASE_RAW_DIR="/home/xavierzeng/workspace/data/s1_data_temp"
BASE_OUTPUT_DIR="/home/xavierzeng/workspace/data/lerobot_datasets"

# Conversion settings
FPS=30
ROBOT_TYPE="S1-stationary"
HDF5_COMPRESSED="--hdf5-compressed"
VIDEO_ENCODING="--video-encoding"
REPLACE_STATE_WITH_ACTION="--replace-state-with-action"  # Set to "--replace-state-with-action" to enable and "" to disable
NPROC=2
NTHREADS=2
NUM_WORKERS=4

# Parallel processing settings
MAX_PARALLEL_JOBS=5  # Number of datasets to process in parallel

# ============================================================================
# Dataset List
# ============================================================================

# Format: "subdirectory:dataset_repo_id[:coarse_prompt]"
# The third field (coarse_prompt) is optional. If provided, it will override the prompt from JSON.
DATASETS=(
    "0827_Fold_clothes_s1_19:0827_Fold_clothes_s1_19/lerobot_so3_data_30hz:fold the upright position clothes"
    "0828_Fold_clothes_s1_19:0828_Fold_clothes_s1_19/lerobot_so3_data_30hz:fold the upright position clothes"
    "20250916_fold_clothes_s1_26:20250916_fold_clothes_s1_26/lerobot_so3_data_30hz:fold the upright position clothes"
    "20250917_fold_clothes_s1_26:20250917_fold_clothes_s1_26/lerobot_so3_data_30hz:fold the upright position clothes"
    "20250917_fold_clothes_second_s1_26:20250917_fold_clothes_second_s1_26/lerobot_so3_data_30hz:fold the upright position clothes"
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

    # Parse dataset specification (subdirectory:repo_id[:coarse_prompt])
    local subdir="${dataset_spec%%:*}"
    local rest="${dataset_spec#*:}"
    local repo_id="${rest%%:*}"
    local coarse_prompt=""

    # Check if coarse_prompt is provided (third field)
    if [[ "${rest}" == *:* ]]; then
        coarse_prompt="${rest#*:}"
    fi

    local raw_path="${BASE_RAW_DIR}/${subdir}"
    local output_path="${BASE_OUTPUT_DIR}"  # 只使用基础输出目录，dataset_name会被转换脚本拼接

    log_info "=========================================="
    log_info "Processing: ${subdir}"
    log_info "Repository ID: ${repo_id}"
    if [[ -n "${coarse_prompt}" ]]; then
        log_info "Custom Coarse Prompt: ${coarse_prompt}"
    fi
    log_info "=========================================="

    # Check if raw path exists
    if [[ ! -d "${raw_path}" ]]; then
        log_error "Raw path not found: ${raw_path}"
        return 1
    fi

    # Check if hdf5 directory exists
    if [[ ! -d "${raw_path}/hdf5" ]]; then
        log_error "HDF5 directory not found: ${raw_path}/hdf5"
        return 1
    fi

    # Check if Labels directory exists
    if [[ ! -d "${raw_path}/Labels" ]]; then
        log_error "Labels directory not found: ${raw_path}/Labels"
        return 1
    fi

    # Create output directory
    mkdir -p "${output_path}"

    # Check if converter script exists
    if [[ ! -f "${CONVERTER_SCRIPT}" ]]; then
        log_error "Converter script not found: ${CONVERTER_SCRIPT}"
        echo "FAIL:${dataset_spec}" >> "${TEMP_RESULT_FILE}" 2>/dev/null || true
        return 1
    fi

    # Run conversion
    log_info "Running conversion..."

    # Build command with optional coarse_prompt
    if [[ -n "${coarse_prompt}" ]]; then
        python3 "${CONVERTER_SCRIPT}" \
            --raw-path "${raw_path}" \
            --output-path "${output_path}" \
            --dataset-name "${repo_id}" \
            --fps ${FPS} \
            --robot-type "${ROBOT_TYPE}" \
            ${HDF5_COMPRESSED} \
            ${VIDEO_ENCODING} \
            ${REPLACE_STATE_WITH_ACTION} \
            --nproc ${NPROC} \
            --nthreads ${NTHREADS} \
            --num-workers ${NUM_WORKERS} \
            --coarse-prompt "${coarse_prompt}"
    else
        python3 "${CONVERTER_SCRIPT}" \
            --raw-path "${raw_path}" \
            --output-path "${output_path}" \
            --dataset-name "${repo_id}" \
            --fps ${FPS} \
            --robot-type "${ROBOT_TYPE}" \
            ${HDF5_COMPRESSED} \
            ${VIDEO_ENCODING} \
            ${REPLACE_STATE_WITH_ACTION} \
            --nproc ${NPROC} \
            --nthreads ${NTHREADS} \
            --num-workers ${NUM_WORKERS}
    fi

    if [[ $? -eq 0 ]]; then
        log_success "Completed: ${subdir}"
        echo "SUCCESS:${dataset_spec}" >> "${TEMP_RESULT_FILE}" 2>/dev/null || true
        return 0
    else
        log_error "Failed: ${subdir}"
        echo "FAIL:${dataset_spec}" >> "${TEMP_RESULT_FILE}" 2>/dev/null || true
        return 1
    fi
}

# ============================================================================
# Main Execution
# ============================================================================

main() {
    log_info "=========================================="
    log_info "HDF5 to LeRobot Batch Converter"
    log_info "=========================================="
    log_info "Base Raw Directory: ${BASE_RAW_DIR}"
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
        export BASE_RAW_DIR BASE_OUTPUT_DIR FPS ROBOT_TYPE HDF5_COMPRESSED VIDEO_ENCODING REPLACE_STATE_WITH_ACTION NPROC NTHREADS NUM_WORKERS CONVERTER_SCRIPT TEMP_RESULT_FILE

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
