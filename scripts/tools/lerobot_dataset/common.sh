#!/usr/bin/env bash
#
# Common utilities for LeRobot dataset scripts.
#

# Compute SCRIPT_DIR and REPO_ROOT for the calling script.
# After calling, use $SCRIPT_DIR and $REPO_ROOT directly.
setup_paths() {
  SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[1]}")" && pwd)"
  REPO_ROOT="$(cd "$SCRIPT_DIR/../../.." && pwd)"
  cd "$REPO_ROOT"
  # Source common utilities
  source "$REPO_ROOT/scripts/common/utils.sh"
}

# Source conda helper and activate environment.
activate_conda() {
  source "$REPO_ROOT/scripts/common/conda.sh"
  conda_activate_env
}
