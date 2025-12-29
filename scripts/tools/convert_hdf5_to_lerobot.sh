#!/bin/bash
# Batch HDF5 to LeRobot Conversion Script.
# Supports multi-directory processing with parallel conversion.
#
# Usage:
#   1) 在脚本内的 “Configuration / Dataset List” 区域配置路径与 DATASETS
#   2) 运行：bash scripts/tools/convert_hdf5_to_lerobot.sh

set -euo pipefail

export HDF5_USE_FILE_LOCKING=FALSE

# Get repository root directory
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "$REPO_ROOT"

source "$REPO_ROOT/scripts/common/conda.sh"
conda_activate_env

# ============================================================================
# Mode Configuration: "fast" or "standard"
# ============================================================================
CONVERSION_MODE="fast"

if [[ "${CONVERSION_MODE}" == "fast" ]]; then
    CONVERTER_SCRIPT="${REPO_ROOT}/tools/convert_hdf5_to_lerobot_fast.py"
else
    CONVERTER_SCRIPT="${REPO_ROOT}/tools/convert_hdf5_to_lerobot.py"
fi

if [[ ! -f "${CONVERTER_SCRIPT}" ]]; then
    echo "[ERROR] Converter script not found: ${CONVERTER_SCRIPT}" >&2
    exit 1
fi

# ============================================================================
# Configuration
# ============================================================================

# Base directories
BASE_RAW_DIR="/home/xavierzeng/workspace/mnt/nas_data/temp-data/S1_data/processed_data/RL_clothes_Fold_clothes"
BASE_OUTPUT_DIR="/home/xavierzeng/workspace/mnt/data/lerobot_dataset/Fold_clothes"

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
    "hdf5_output_20251219_RL_clothes_Fold_clothes_S1_19_1:hdf5_output_20251219_RL_clothes_Fold_clothes_S1_19_1_left_tidy/lerobot_so3_data_30hz:Orient the garment with the neckline facing left, then fold it."
    "hdf5_output_20251219_RL_clothes_Fold_clothes_S1_19_2:hdf5_output_20251219_RL_clothes_Fold_clothes_S1_19_2_left_tidy/lerobot_so3_data_30hz:Orient the garment with the neckline facing left, then fold it."
    "hdf5_output_20251219_RL_clothes_Fold_clothes_S1_19_3:hdf5_output_20251219_RL_clothes_Fold_clothes_S1_19_3_right_tidy/lerobot_so3_data_30hz:Orient the garment with the neckline facing right, then fold it."
    "hdf5_output_20251219_RL_clothes_Fold_clothes_S1_19_right_1:hdf5_output_20251219_RL_clothes_Fold_clothes_S1_19_right_1_tidy/lerobot_so3_data_30hz:Orient the garment with the neckline facing right, then fold it."
    "hdf5_output_20251222_RL_clothes_Fold_clothes_S1_5_left_3:hdf5_output_20251222_RL_clothes_Fold_clothes_S1_5_left_3_tidy/lerobot_so3_data_30hz:Orient the garment with the neckline facing left, then fold it."
    "hdf5_output_20251222_RL_clothes_Fold_clothes_S1_5_right_1:hdf5_output_20251222_RL_clothes_Fold_clothes_S1_5_right_1_tidy/lerobot_so3_data_30hz:Orient the garment with the neckline facing right, then fold it."
    "hdf5_output_20251222_RL_clothes_Fold_clothes_S1_19_left_1:hdf5_output_20251222_RL_clothes_Fold_clothes_S1_19_left_1_tidy/lerobot_so3_data_30hz:Orient the garment with the neckline facing left, then fold it."
    "hdf5_output_20251222_RL_clothes_Fold_clothes_S1_19_left_2:hdf5_output_20251222_RL_clothes_Fold_clothes_S1_19_left_2_tidy/lerobot_so3_data_30hz:Orient the garment with the neckline facing left, then fold it."
    "hdf5_output_20251223_RL_clothes_Fold_clothes_S1_5_left_3:hdf5_output_20251223_RL_clothes_Fold_clothes_S1_5_left_3_tidy/lerobot_so3_data_30hz:Orient the garment with the neckline facing left, then fold it."
    "hdf5_output_20251223_RL_clothes_Fold_clothes_S1_19_left_1:hdf5_output_20251223_RL_clothes_Fold_clothes_S1_19_left_1_tidy/lerobot_so3_data_30hz:Orient the garment with the neckline facing left, then fold it."
    "hdf5_output_20251223_RL_clothes_Fold_clothes_S1_19_left_2/hdf5_output_20251223_RL_clothes_Fold_clothes_S1_19_left_2_tidy/lerobot_so3_data_30hz:Orient the garment with the neckline facing left, then fold it."
    "hdf5_output_20251223_RL_clothes_Fold_clothes_S1_19_left_4:hdf5_output_20251223_RL_clothes_Fold_clothes_S1_19_left_4_tidy/lerobot_so3_data_30hz:Orient the garment with the neckline facing left, then fold it."
    # "hdf5_output_20251205_Diversity_Folding_clothes_S1_10_horizon_paved_2:20251205_Diversity_Folding_clothes_S1_10_horizon_paved_2_right/lerobot_so3_data_30hz:Orient the garment with the neckline facing right, then fold it."
)

# ============================================================================
# Helper Functions
# ============================================================================

log_error() {
    echo "[ERROR] $1" >&2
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

    if [[ "${rest}" == *:* ]]; then
        coarse_prompt="${rest#*:}"
    fi

    local raw_path="${BASE_RAW_DIR}/${subdir}"
    local output_path="${BASE_OUTPUT_DIR}"

    echo "=========================================="
    echo "Processing: ${subdir}"
    echo "=========================================="

    # Validate paths
    if [[ ! -d "${raw_path}/hdf5" ]]; then
        log_error "HDF5 directory not found: ${raw_path}/hdf5"
        echo "FAIL:${dataset_spec}" >> "${TEMP_RESULT_FILE}" 2>/dev/null || true
        return 1
    fi

    if [[ -z "${coarse_prompt}" ]] && [[ ! -d "${raw_path}/Labels" ]]; then
        log_error "Labels directory not found and no custom prompt provided"
        echo "FAIL:${dataset_spec}" >> "${TEMP_RESULT_FILE}" 2>/dev/null || true
        return 1
    fi

    # Run conversion (Python script handles all logging)
    mkdir -p "${output_path}"

    local -a cmd=(
        python "${CONVERTER_SCRIPT}"
        --raw-path "${raw_path}"
        --output-path "${output_path}"
        --dataset-name "${repo_id}"
        --fps "${FPS}"
        --robot-type "${ROBOT_TYPE}"
        --nproc "${NPROC}"
        --nthreads "${NTHREADS}"
        --num-workers "${NUM_WORKERS}"
    )

    if [[ -n "${HDF5_COMPRESSED}" ]]; then
        cmd+=(${HDF5_COMPRESSED})
    fi
    if [[ -n "${VIDEO_ENCODING}" ]]; then
        cmd+=(${VIDEO_ENCODING})
    fi
    if [[ -n "${REPLACE_STATE_WITH_ACTION}" ]]; then
        cmd+=(${REPLACE_STATE_WITH_ACTION})
    fi
    if [[ -n "${coarse_prompt}" ]]; then
        cmd+=(--coarse-prompt "${coarse_prompt}")
    fi

    if "${cmd[@]}"; then
        echo "✓ ${subdir}"
        echo "SUCCESS:${dataset_spec}" >> "${TEMP_RESULT_FILE}" 2>/dev/null || true
        return 0
    else
        echo "✗ ${subdir}"
        echo "FAIL:${dataset_spec}" >> "${TEMP_RESULT_FILE}" 2>/dev/null || true
        return 1
    fi
}

# ============================================================================
# Main Execution
# ============================================================================

main() {
    echo "=========================================="
    echo "HDF5 to LeRobot Batch Converter"
    echo "Datasets: ${#DATASETS[@]}"
    echo "Parallel Jobs: ${MAX_PARALLEL_JOBS}"
    echo "=========================================="

    mkdir -p "${BASE_OUTPUT_DIR}"

    # Track successes and failures
    declare -a SUCCESS_LIST
    declare -a FAILURE_LIST

    # Create temporary result file for parallel processing
    TEMP_RESULT_FILE="$(mktemp)"
    export TEMP_RESULT_FILE
    trap 'rm -f "${TEMP_RESULT_FILE:-}"' EXIT

    # Process datasets
    if [[ ${MAX_PARALLEL_JOBS} -gt 1 ]]; then
        # Export functions for parallel execution
        export -f process_dataset log_error
        export BASE_RAW_DIR BASE_OUTPUT_DIR FPS ROBOT_TYPE HDF5_COMPRESSED VIDEO_ENCODING REPLACE_STATE_WITH_ACTION NPROC NTHREADS NUM_WORKERS CONVERTER_SCRIPT TEMP_RESULT_FILE

        printf '%s\n' "${DATASETS[@]}" | \
            xargs -I {} -P ${MAX_PARALLEL_JOBS} bash -c 'process_dataset "$@"' _ {} || true

        # Read results
        if [[ -f "${TEMP_RESULT_FILE}" ]]; then
            while IFS=: read -r status dataset_spec; do
                [[ "${status}" == "SUCCESS" ]] && SUCCESS_LIST+=("${dataset_spec}")
                [[ "${status}" == "FAIL" ]] && FAILURE_LIST+=("${dataset_spec}")
            done < "${TEMP_RESULT_FILE}"
        fi
    else
        for dataset_spec in "${DATASETS[@]}"; do
            if process_dataset "${dataset_spec}"; then
                SUCCESS_LIST+=("${dataset_spec}")
            else
                FAILURE_LIST+=("${dataset_spec}")
            fi
        done
    fi

    # Print summary
    echo "=========================================="
    echo "Summary: ${#SUCCESS_LIST[@]} succeeded, ${#FAILURE_LIST[@]} failed"
    echo "=========================================="

    [[ ${#FAILURE_LIST[@]} -gt 0 ]] && exit 1
}

# Run main function
main "$@"
