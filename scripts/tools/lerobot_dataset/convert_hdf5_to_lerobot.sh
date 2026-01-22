#!/bin/bash
# Convert HDF5 to LeRobot datasets (supports multiple datasets).
#
# Usage:
#   bash scripts/tools/lerobot_dataset/convert_hdf5_to_lerobot.sh -r <dir> -O <dir> -d <spec> [options]
#
# Options:
#   -r, --raw_dir                 Raw root directory (required)
#   -O, --output_dir              Output root directory (required)
#   -d, --dataset                 Dataset spec, can be repeated (see format below)
#   -m, --mode                    fast|standard (default: fast)
#   -f, --fps                     FPS (default: 30)
#   -R, --robot_type              Robot type (default: S1-stationary)
#   -N, --nproc                   Processes (default: 2)
#   -T, --nthreads                Threads per process (default: 2)
#   -w, --num_workers             DataLoader workers (optional)
#   -S, --replace_state_with_action Enable replace-state-with-action
#   -p, --parallel                Number of parallel tasks (default: 1)
#
# Dataset spec format:
#   subdir:repo_id[:coarse_prompt]
#
# Example:
#   bash scripts/tools/lerobot_dataset/convert_hdf5_to_lerobot.sh -r /data/raw -O /data/lerobot -d "dataset:repo_id"

set -euo pipefail

export HDF5_USE_FILE_LOCKING=FALSE

RAW_DIR="/home/xavierzeng/workspace/mnt/nas_data/temp-data/S1_data/processed_data/"
OUTPUT_DIR="/home/xavierzeng/workspace/data/lerobot_datasets/Astribot_s1/test"
MODE="fast"
FPS=30
ROBOT_TYPE="S1-stationary"
NPROC=2
NTHREADS=2
NUM_WORKERS="4"
REPLACE_STATE_WITH_ACTION="true"
PARALLEL=1
DATASETS=(
"hdf5_output_20260121_test_test_more_S1_30_test:hdf5_output_20260121_test_test_more_S1_30_test/lerobot_data_so3_30hz:no prompt"
)

# Mode to script mapping
declare -A MODE_SCRIPTS=(
  ["fast"]="tools/lerobot_dataset/convert_hdf5_to_lerobot_fast.py"
  ["standard"]="tools/lerobot_dataset/convert_hdf5_to_lerobot.py"
)

while [[ $# -gt 0 ]]; do
  case $1 in
    -r|--raw_dir)                   RAW_DIR="$2"; shift 2 ;;
    -O|--output_dir)                OUTPUT_DIR="$2"; shift 2 ;;
    -d|--dataset)                   DATASETS+=("$2"); shift 2 ;;
    -m|--mode)                      MODE="$2"; shift 2 ;;
    -f|--fps)                       FPS="$2"; shift 2 ;;
    -R|--robot_type)                ROBOT_TYPE="$2"; shift 2 ;;
    -N|--nproc)                     NPROC="$2"; shift 2 ;;
    -T|--nthreads)                  NTHREADS="$2"; shift 2 ;;
    -w|--num_workers)               NUM_WORKERS="$2"; shift 2 ;;
    -S|--replace_state_with_action) REPLACE_STATE_WITH_ACTION="true"; shift ;;
    -p|--parallel)                  PARALLEL="$2"; shift 2 ;;
    *) echo "Unknown argument: $1" >&2; exit 1 ;;
  esac
done

source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
setup_paths
activate_conda

require_var "raw_dir" "$RAW_DIR"
require_var "output_dir" "$OUTPUT_DIR"
require_dir "$RAW_DIR" "Raw dir"
[[ ${#DATASETS[@]} -gt 0 ]] || { echo "Error: provide --dataset" >&2; exit 1; }
[[ -v "MODE_SCRIPTS[$MODE]" ]] || { echo "Error: --mode must be fast|standard, got: $MODE" >&2; exit 1; }

CONVERTER_SCRIPT="${MODE_SCRIPTS[$MODE]}"
require_file "$CONVERTER_SCRIPT" "Converter script"
mkdir -p "$OUTPUT_DIR"

# Convert a single dataset
run_dataset_conversion() {
  local dataset_spec="$1"
  local subdir="${dataset_spec%%:*}"
  local rest="${dataset_spec#*:}"
  local repo_id="${rest%%:*}"
  local coarse_prompt=""
  [[ "$rest" == *:* ]] && coarse_prompt="${rest#*:}"

  local raw_path="${RAW_DIR%/}/$subdir"
  require_dir "$raw_path/hdf5" "HDF5 dir"
  [[ -n "$coarse_prompt" || -d "$raw_path/Labels" ]] || { echo "Labels dir not found (and no coarse_prompt): $raw_path/Labels" >&2; return 1; }

  local CMD=(python "$CONVERTER_SCRIPT"
    --raw-path "$raw_path" --output-path "$OUTPUT_DIR" --dataset-name "$repo_id"
    --fps "$FPS" --robot-type "$ROBOT_TYPE" --nproc "$NPROC"
    --nthreads "$NTHREADS"
  )
  [[ -n "$NUM_WORKERS" ]] && CMD+=(--num-workers "$NUM_WORKERS")
  [[ "$REPLACE_STATE_WITH_ACTION" == "true" ]] && CMD+=(--replace-state-with-action)
  [[ -n "$coarse_prompt" ]] && CMD+=(--coarse-prompt "$coarse_prompt")

  log_header "Convert HDF5 -> LeRobot"
  log_kv "mode" "$MODE"
  log_kv "raw_path" "$raw_path"
  log_kv "output_path" "$OUTPUT_DIR"
  log_kv "dataset_name" "$repo_id"
  log_kv "fps" "$FPS"
  log_kv "robot_type" "$ROBOT_TYPE"
  log_kv "nproc" "$NPROC"
  log_kv "nthreads" "$NTHREADS"
  log_kv "num_workers" "$NUM_WORKERS"
  [[ "$REPLACE_STATE_WITH_ACTION" == "true" ]] && log_kv "replace_state_with_action" "true"
  log_separator
  echo ""

  "${CMD[@]}"
}

run_parallel_batches "$PARALLEL" run_dataset_conversion "${DATASETS[@]}"
