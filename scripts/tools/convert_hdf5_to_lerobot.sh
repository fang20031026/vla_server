#!/bin/bash
# Convert HDF5 to LeRobot datasets (supports multiple datasets).
#
# Usage:
#   bash scripts/tools/convert_hdf5_to_lerobot.sh --raw_root <dir> --output_root <dir> (--dataset <spec> | --datasets_file <file>) [--mode fast|standard] [--fps N] [--robot_type STR] [--nproc N] [--nthreads N] [--num_workers N] [--replace_state_with_action]
#
# Options:
#       --raw_root                    Raw root directory (required)
#       --output_root                 Output root directory (required)
#       --dataset                     Dataset spec, can be repeated (see format below)
#       --datasets_file               Text file with dataset specs (one per line, supports # comments)
#       --mode                        fast|standard (default: fast)
#       --fps                         FPS (default: 30)
#       --robot_type                  Robot type (default: S1-stationary)
#       --nproc                       Processes (default: 2)
#       --nthreads                    Threads per process (default: 2)
#       --num_workers                 DataLoader workers (optional)
#       --replace_state_with_action   Enable replace-state-with-action
#
# Dataset spec format:
#   subdir:repo_id[:coarse_prompt]
#
# Examples:
#   bash scripts/tools/convert_hdf5_to_lerobot.sh --raw_root /data/raw --output_root /data/lerobot --dataset "hdf5_out_001:Fold/lerobot_so3_data_30hz"
#   bash scripts/tools/convert_hdf5_to_lerobot.sh --raw_root /data/raw --output_root /data/lerobot --datasets_file ./datasets.txt --mode fast

set -euo pipefail

export HDF5_USE_FILE_LOCKING=FALSE

RAW_ROOT=""
OUTPUT_ROOT=""
MODE="fast"
FPS=30
ROBOT_TYPE="S1-stationary"
NPROC=2
NTHREADS=2
NUM_WORKERS=""
REPLACE_STATE_WITH_ACTION="false"
DATASETS_FILE=""
DATASETS=()

while [[ $# -gt 0 ]]; do
  case $1 in
    --raw_root)                  RAW_ROOT="$2"; shift 2 ;;
    --output_root)               OUTPUT_ROOT="$2"; shift 2 ;;
    --dataset)                   DATASETS+=("$2"); shift 2 ;;
    --datasets_file)             DATASETS_FILE="$2"; shift 2 ;;
    --mode)                      MODE="$2"; shift 2 ;;
    --fps)                       FPS="$2"; shift 2 ;;
    --robot_type)                ROBOT_TYPE="$2"; shift 2 ;;
    --nproc)                     NPROC="$2"; shift 2 ;;
    --nthreads)                  NTHREADS="$2"; shift 2 ;;
    --num_workers)               NUM_WORKERS="$2"; shift 2 ;;
    --replace_state_with_action) REPLACE_STATE_WITH_ACTION="true"; shift 1 ;;
    *) echo "Unknown argument: $1" >&2; exit 1 ;;
  esac
done

[[ -z "$RAW_ROOT" ]] && { echo "Error: --raw_root is required" >&2; exit 1; }
[[ -z "$OUTPUT_ROOT" ]] && { echo "Error: --output_root is required" >&2; exit 1; }
[[ -d "$RAW_ROOT" ]] || { echo "Raw root not found: $RAW_ROOT" >&2; exit 1; }

if [[ -n "$DATASETS_FILE" ]]; then
  [[ -f "$DATASETS_FILE" ]] || { echo "Datasets file not found: $DATASETS_FILE" >&2; exit 1; }
  while IFS= read -r line; do
    [[ -z "$line" || "$line" == \#* ]] && continue
    DATASETS+=("$line")
  done < "$DATASETS_FILE"
fi

[[ ${#DATASETS[@]} -gt 0 ]] || { echo "Error: provide --dataset or --datasets_file" >&2; exit 1; }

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

for dataset_spec in "${DATASETS[@]}"; do
  subdir="${dataset_spec%%:*}"
  rest="${dataset_spec#*:}"
  repo_id="${rest%%:*}"
  coarse_prompt=""
  if [[ "$rest" == *:* ]]; then
    coarse_prompt="${rest#*:}"
  fi

  raw_path="${RAW_ROOT%/}/$subdir"
  [[ -d "$raw_path/hdf5" ]] || { echo "HDF5 dir not found: $raw_path/hdf5" >&2; exit 1; }
  if [[ -z "$coarse_prompt" && ! -d "$raw_path/Labels" ]]; then
    echo "Labels dir not found (and no coarse_prompt): $raw_path/Labels" >&2
    exit 1
  fi

  CMD=(python "$CONVERTER_SCRIPT"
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
done

