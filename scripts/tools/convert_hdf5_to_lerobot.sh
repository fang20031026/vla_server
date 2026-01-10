#!/bin/bash
# Convert HDF5 to LeRobot datasets (supports multiple datasets).
#
# Usage:
#   bash scripts/tools/convert_hdf5_to_lerobot.sh -r <dir> -O <dir> -d <spec> [--mode fast|standard] [--fps N] [--robot_type STR] [--nproc N] [--nthreads N] [--num_workers N] [--replace_state_with_action] [-p|--parallel N]
#
# Options:
#   -r, --raw_root                Raw root directory (required)
#   -O, --output_root             Output root directory (required)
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
#   bash scripts/tools/convert_hdf5_to_lerobot.sh -r /data/raw -O /data/lerobot -d "dataset:repo_id"

set -euo pipefail

export HDF5_USE_FILE_LOCKING=FALSE

RAW_ROOT="/media/xavierzeng/TSD302/data"
OUTPUT_ROOT="/home/xavierzeng/workspace/mnt/data/lerobot_dataset/Fold_clothes"
MODE="standard"
FPS=30
ROBOT_TYPE="S1-stationary"
NPROC=2
NTHREADS=2
NUM_WORKERS=""
REPLACE_STATE_WITH_ACTION="false"
DATASETS=(
# "hdf5_output_RL_20260108_150957_fold_clothes_pi05/hdf5_output_RL_20260108_150957_fold_clothes_pi05:hdf5_output_RL_20260108_150957_fold_clothes_pi05/lerobot_so3_data_30hz:Arrange the garment and fold it."
# "hdf5_output_RL_20260108_185113_fold_clothes_pi05/hdf5_output_RL_20260108_185113_fold_clothes_pi05:hdf5_output_RL_20260108_185113_fold_clothes_pi05/lerobot_so3_data_30hz:Arrange the garment and fold it."
# "hdf5_output_RL_20260108_191153_fold_clothes_pi05/hdf5_output_RL_20260108_191153_fold_clothes_pi05:hdf5_output_RL_20260108_191153_fold_clothes_pi05/lerobot_so3_data_30hz:Arrange the garment and fold it."
"hdf5_output_RL_20260108_221716_fold_clothes_pi05/hdf5_output_RL_20260108_221716_fold_clothes_pi05:hdf5_output_RL_20260108_221716_fold_clothes_pi05/lerobot_so3_data_30hz:Arrange the garment and fold it."
)
PARALLEL=2

while [[ $# -gt 0 ]]; do
  case $1 in
    -r|--raw_root)               RAW_ROOT="$2"; shift 2 ;;
    -O|--output_root)            OUTPUT_ROOT="$2"; shift 2 ;;
    -d|--dataset)                DATASETS+=("$2"); shift 2 ;;
    -m|--mode)                   MODE="$2"; shift 2 ;;
    -f|--fps)                    FPS="$2"; shift 2 ;;
    -R|--robot_type)             ROBOT_TYPE="$2"; shift 2 ;;
    -N|--nproc)                  NPROC="$2"; shift 2 ;;
    -T|--nthreads)               NTHREADS="$2"; shift 2 ;;
    -w|--num_workers)            NUM_WORKERS="$2"; shift 2 ;;
    -S|--replace_state_with_action) REPLACE_STATE_WITH_ACTION="true"; shift 1 ;;
    -p|--parallel)               PARALLEL="$2"; shift 2 ;;
    *) echo "Unknown argument: $1" >&2; exit 1 ;;
  esac
done

[[ -z "$RAW_ROOT" ]] && { echo "Error: --raw_root is required" >&2; exit 1; }
[[ -z "$OUTPUT_ROOT" ]] && { echo "Error: --output_root is required" >&2; exit 1; }
[[ -d "$RAW_ROOT" ]] || { echo "Raw root not found: $RAW_ROOT" >&2; exit 1; }

[[ ${#DATASETS[@]} -gt 0 ]] || { echo "Error: provide --dataset" >&2; exit 1; }

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "$REPO_ROOT"

source "$REPO_ROOT/scripts/common/conda.sh"
conda_activate_env

if [[ "$MODE" == "fast" ]]; then
  CONVERTER_SCRIPT="tools/lerobot_dataset/convert_hdf5_to_lerobot_fast.py"
elif [[ "$MODE" == "standard" ]]; then
  CONVERTER_SCRIPT="tools/lerobot_dataset/convert_hdf5_to_lerobot.py"
else
  echo "Error: --mode must be fast|standard, got: $MODE" >&2
  exit 1
fi

[[ -f "$CONVERTER_SCRIPT" ]] || { echo "Converter script not found: $CONVERTER_SCRIPT" >&2; exit 1; }

mkdir -p "$OUTPUT_ROOT"

# Function to run a single dataset conversion
run_dataset_conversion() {
  local dataset_spec="$1"
  local subdir="${dataset_spec%%:*}"
  local rest="${dataset_spec#*:}"
  local repo_id="${rest%%:*}"
  local coarse_prompt=""
  if [[ "$rest" == *:* ]]; then
    coarse_prompt="${rest#*:}"
  fi

  local raw_path="${RAW_ROOT%/}/$subdir"
  [[ -d "$raw_path/hdf5" ]] || { echo "HDF5 dir not found: $raw_path/hdf5" >&2; return 1; }
  if [[ -z "$coarse_prompt" && ! -d "$raw_path/Labels" ]]; then
    echo "Labels dir not found (and no coarse_prompt): $raw_path/Labels" >&2
    return 1
  fi

  local CMD=(python "$CONVERTER_SCRIPT"
    --raw-path "$raw_path"
    --output-path "$OUTPUT_ROOT"
    --dataset-name "$repo_id"
    --fps "$FPS"
    --robot-type "$ROBOT_TYPE"
    --nproc "$NPROC"
    --nthreads "$NTHREADS"
  )
  if [[ -n "$NUM_WORKERS" ]]; then
    CMD+=(--num-workers "$NUM_WORKERS")
  fi
  if [[ "$REPLACE_STATE_WITH_ACTION" == "true" ]]; then
    CMD+=(--replace-state-with-action)
  fi
  if [[ -n "$coarse_prompt" ]]; then
    CMD+=(--coarse-prompt "$coarse_prompt")
  fi

  echo "=========================================="
  echo "Convert HDF5 -> LeRobot"
  echo "=========================================="
  echo "mode:         $MODE"
  echo "raw_path:     $raw_path"
  echo "output_root:  $OUTPUT_ROOT"
  echo "dataset_name: $repo_id"
  echo "fps:          $FPS"
  echo "robot_type:   $ROBOT_TYPE"
  echo "nproc:        $NPROC"
  echo "nthreads:     $NTHREADS"
  if [[ -n "$NUM_WORKERS" ]]; then
    echo "num_workers:  $NUM_WORKERS"
  fi
  if [[ "$REPLACE_STATE_WITH_ACTION" == "true" ]]; then
    echo "replace_state_with_action: true"
  fi
  echo "=========================================="
  echo ""

  "${CMD[@]}"
}

# Run tasks in parallel with controlled concurrency (batch mode)
total=${#DATASETS[@]}
batch=0

echo "=========================================="
echo "Total datasets: $total, Parallel: $PARALLEL"
echo "=========================================="
echo ""

for ((i=0; i<total; i+=PARALLEL)); do
    batch=$((batch + 1))
    batch_end=$((i + PARALLEL))
    if ((batch_end > total)); then
        batch_end=$total
    fi

    echo "[Batch $batch] Starting tasks $((i+1))-$batch_end of $total"

    # Start a batch of tasks
    for ((j=i; j<batch_end; j++)); do
        dataset_spec="${DATASETS[j]}"
        echo "  [$(date '+%H:%M:%S')] Starting: $dataset_spec"
        run_dataset_conversion "$dataset_spec" &
    done

    # Wait for this batch to complete
    wait
    echo "[Batch $batch] Completed"
    echo ""
done

echo ""
echo "=========================================="
echo "All tasks completed!"
echo "=========================================="

