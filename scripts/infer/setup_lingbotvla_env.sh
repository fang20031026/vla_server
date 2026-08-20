#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
VENDOR_ROOT="${VENDOR_ROOT:-$REPO_ROOT/third_parts/lingbot_vla_v2}"
ENV_NAME="${CONDA_ENV:-lingbotvla}"

if [[ ! -d "$VENDOR_ROOT" ]]; then
    echo "LingBotVLA vendor root not found: $VENDOR_ROOT" >&2
    exit 1
fi

cd "$VENDOR_ROOT"
bash tools/create_train_env.sh --env-name "$ENV_NAME" "$@"
