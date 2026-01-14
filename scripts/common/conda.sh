#!/usr/bin/env bash
#
# Shared conda activation helper for repo scripts.
#
# The default conda base/env values below are auto-updated by `install.sh`.
#

# BEGIN AUTO-UPDATED DEFAULTS
CONDA_BASE_DEFAULT="/kpfs-regular/xavier/miniconda3"
CONDA_ENV_DEFAULT="robot_learning_dev"
# END AUTO-UPDATED DEFAULTS

conda_activate_env() {
  local env_name="${1:-${CONDA_ENV:-${CONDA_ENV_DEFAULT:-}}}"
  if [[ -z "${env_name}" ]]; then
    echo "Error: missing conda env name (set CONDA_ENV or pass as arg)." >&2
    return 1
  fi

  local conda_base="${CONDA_BASE:-${CONDA_BASE_DEFAULT:-}}"
  if [[ -z "${conda_base}" || ! -d "${conda_base}" ]]; then
    conda_base=""
  fi

  if [[ -z "${conda_base}" ]]; then
    if command -v conda >/dev/null 2>&1; then
      conda_base="$(conda info --base 2>/dev/null || true)"
    elif [[ -n "${CONDA_EXE:-}" ]]; then
      conda_base="$(cd "$(dirname "${CONDA_EXE}")/.." && pwd)"
    fi
  fi

  if [[ -z "${conda_base}" ]]; then
    echo "Error: unable to determine conda base (set CONDA_BASE or run install.sh)." >&2
    return 1
  fi

  local conda_sh="${conda_base}/etc/profile.d/conda.sh"
  if [[ ! -f "${conda_sh}" ]]; then
    echo "Error: conda.sh not found: ${conda_sh} (CONDA_BASE=${conda_base})" >&2
    return 1
  fi

  # shellcheck disable=SC1090
  source "${conda_sh}"

  conda activate "${env_name}"
}
