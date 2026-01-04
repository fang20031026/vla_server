#!/bin/bash
# Fast version: Tokenize LeRobot actions and write action_token back to parquet.
# Processes each repo_id separately for better performance.
#
# Usage:
#   bash scripts/tools/write_action_token_to_lerobot.sh [-c <config_path>] [-o <output_key>] [-t <tokenizer_name_or_path>]
#
# Defaults:
#   config_path: configs/train_example/example_pi05.yaml
#   tokenizer_name_or_path: physical-intelligence/fast
#
# Examples:
#   bash scripts/tools/write_action_token_to_lerobot.sh
#   bash scripts/tools/write_action_token_to_lerobot.sh -c configs/train_ksy/pi05_fold_clothes_right_cfg.yaml

set -euo pipefail
export TOKENIZERS_PARALLELISM=false

# Defaults
CONFIG_PATH=""
OUTPUT_KEY="action_token"
TOKENIZER_NAME_OR_PATH="physical-intelligence/fast"
BATCH_SIZE=512
NUM_WORKERS=8

while [[ $# -gt 0 ]]; do
  case $1 in
    -c|--config_path) CONFIG_PATH="$2"; shift 2 ;;
    -o|--output_key) OUTPUT_KEY="$2"; shift 2 ;;
    -t|--tokenizer_name_or_path) TOKENIZER_NAME_OR_PATH="$2"; shift 2 ;;
    -b|--batch_size) BATCH_SIZE="$2"; shift 2 ;;
    -w|--num_workers) NUM_WORKERS="$2"; shift 2 ;;
    *) echo "Unknown argument: $1" >&2; exit 1 ;;
  esac
done

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
cd "$REPO_ROOT"

source "$REPO_ROOT/scripts/common/conda.sh"
conda_activate_env

if [[ -z "${CONFIG_PATH}" ]]; then
  CONFIG_PATH="$REPO_ROOT/configs/train_example/example_pi05.yaml"
fi

if [[ ! -f "${CONFIG_PATH}" ]]; then
  echo "Config file not found: ${CONFIG_PATH}" >&2
  exit 1
fi

echo "=========================================="
echo "Write Action Token To LeRobot (Fast)"
echo "=========================================="
echo "config_path:                  ${CONFIG_PATH}"
echo "output_key:                   ${OUTPUT_KEY}"
echo "tokenizer_name_or_path:       ${TOKENIZER_NAME_OR_PATH}"
echo "batch_size:                   ${BATCH_SIZE}"
echo "num_workers:                  ${NUM_WORKERS}"
echo "=========================================="
echo ""

CMD=(python tools/action_token/write_action_token_to_lerobot.py
  --config_path "${CONFIG_PATH}"
  --output_key "${OUTPUT_KEY}"
  --tokenizer_name_or_path "${TOKENIZER_NAME_OR_PATH}"
  --batch_size "${BATCH_SIZE}"
  --num_workers "${NUM_WORKERS}"
)

"${CMD[@]}"
