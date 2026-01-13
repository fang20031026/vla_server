#!/bin/bash
# Checkpoint cleanup script
# Usage: bash scripts/tools/checkpoint_cleanup.sh /path/to/checkpoints/experiment_name [--dry-run]

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"

if [ $# -lt 1 ]; then
    echo "Usage: $0 <checkpoint_dir> [--dry-run] [--keep <pattern>] [--verbose]"
    echo ""
    echo "Examples:"
    echo "  $0 /kpfs-regular/xavier/code/checkpoints/pi05star/pi05star_fold_clothes_0110_70"
    echo "  $0 /kpfs-regular/xavier/code/checkpoints/pi05star/pi05star_fold_clothes_0110_70 --dry-run"
    echo "  $0 /kpfs-regular/xavier/code/checkpoints/pi05star/pi05star_fold_clothes_0110_70 --keep '*.txt'"
    exit 1
fi

CHECKPOINT_DIR="$1"
shift

echo "Project root: ${PROJECT_ROOT}"
echo "Checkpoint directory: ${CHECKPOINT_DIR}"
echo ""

python "${PROJECT_ROOT}/tools/checkpoint_cleanup.py" "${CHECKPOINT_DIR}" "$@"
