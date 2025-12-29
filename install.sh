#!/bin/bash
#
# Development setup script for robot-learning-framework
# - Create conda env: robot_learning by default (python=3.11)
# - Install lerobot + this repo in editable mode
# - Replace transformers modules from third_parts/transformers_replace
#

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CONDA_ENV_NAME="robot_learning"
PYTHON_VERSION="3.11"

usage() {
  echo "Usage: bash install.sh [-n|--env <env_name>] [env_name]" >&2
  echo "Default env name: robot_learning" >&2
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    -h|--help)
      usage
      exit 0
      ;;
    -n|--env|--name)
      if [[ $# -lt 2 || -z "${2:-}" ]]; then
        echo "Error: missing value for $1" >&2
        usage
        exit 1
      fi
      CONDA_ENV_NAME="$2"
      shift 2
      ;;
    *)
      CONDA_ENV_NAME="$1"
      shift 1
      ;;
  esac
done

echo "==========================================="
echo "Robot Learning Framework - Install"
echo "==========================================="
echo ""

if ! command -v conda >/dev/null 2>&1; then
  echo "Error: conda not found. Please install/initialize Miniconda or Anaconda and try again." >&2
  exit 1
fi

echo "1) Check/Create conda env: ${CONDA_ENV_NAME} (python=${PYTHON_VERSION})"
if conda env list | awk '{print $1}' | grep -qx "${CONDA_ENV_NAME}"; then
  echo "✓ conda env already exists: ${CONDA_ENV_NAME}"
else
  conda create -y -n "${CONDA_ENV_NAME}" "python=${PYTHON_VERSION}"
  echo "✓ conda env created: ${CONDA_ENV_NAME}"
fi

echo ""
echo "2) Install dependencies (editable mode)"
echo "Installing lerobot (editable mode)..."
conda run -n "${CONDA_ENV_NAME}" python -m pip install -e "${SCRIPT_DIR}/third_parts/lerobot"

echo ""
echo "Installing robot-learning-framework (editable mode)..."
conda run -n "${CONDA_ENV_NAME}" python -m pip install -e "${SCRIPT_DIR}"

echo ""
echo "3) Replace Transformers (third_parts/transformers_replace -> site-packages/transformers)"
TRANSFORMERS_DIR="$(conda run -n "${CONDA_ENV_NAME}" python -c 'import os, transformers; print(os.path.dirname(transformers.__file__))')"
if [[ ! -d "${TRANSFORMERS_DIR}" ]]; then
  echo "Error: transformers install dir not found: ${TRANSFORMERS_DIR}" >&2
  exit 1
fi
cp -r "${SCRIPT_DIR}/third_parts/transformers_replace/"* "${TRANSFORMERS_DIR}/"
echo "✓ Transformers patched at: ${TRANSFORMERS_DIR}"

echo ""
echo "4) Update repo conda defaults (scripts/common/conda.sh)"
CONDA_BASE_PATH="$(conda info --base 2>/dev/null || true)"
if [[ -z "${CONDA_BASE_PATH}" ]]; then
  echo "Error: failed to determine conda base via 'conda info --base'." >&2
  exit 1
fi

CONDA_HELPER="${SCRIPT_DIR}/scripts/common/conda.sh"
mkdir -p "$(dirname "${CONDA_HELPER}")"

if [[ ! -f "${CONDA_HELPER}" ]]; then
  cat > "${CONDA_HELPER}" <<'EOF'
#!/usr/bin/env bash
#
# Shared conda activation helper for repo scripts.
#
# The default conda base/env values below are auto-updated by `install.sh`.
#

# BEGIN AUTO-UPDATED DEFAULTS
CONDA_BASE_DEFAULT=""
CONDA_ENV_DEFAULT="robot_learning"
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
EOF
fi

tmp_file="$(mktemp)"
awk -v base="${CONDA_BASE_PATH}" -v env="${CONDA_ENV_NAME}" '
  BEGIN {in_block=0}
  /^# BEGIN AUTO-UPDATED DEFAULTS$/ {
    print;
    print "CONDA_BASE_DEFAULT=\"" base "\"";
    print "CONDA_ENV_DEFAULT=\"" env "\"";
    in_block=1;
    next
  }
  /^# END AUTO-UPDATED DEFAULTS$/ {
    in_block=0;
    print;
    next
  }
  in_block==1 { next }
  { print }
' "${CONDA_HELPER}" > "${tmp_file}"
mv "${tmp_file}" "${CONDA_HELPER}"
chmod 644 "${CONDA_HELPER}" || true
echo "✓ Updated defaults: CONDA_BASE_DEFAULT=${CONDA_BASE_PATH}, CONDA_ENV_DEFAULT=${CONDA_ENV_NAME}"

echo ""
echo "5) FlashAttention toolchain check (optional)"
echo "Collecting environment info to help choose a compatible flash-attn build..."

conda run -n "${CONDA_ENV_NAME}" python -c "
import sys, platform

def _safe_import(name: str):
    try:
        module = __import__(name)
        return module, None
    except Exception as e:
        return None, e

torch, torch_err = _safe_import('torch')
transformers, tf_err = _safe_import('transformers')

print('Python:', sys.version.split()[0])
print('Platform:', platform.platform())

if torch_err is None:
    print('Torch:', getattr(torch, '__version__', 'unknown'))
    print('Torch CUDA:', getattr(torch.version, 'cuda', None))
    print('CUDA available:', bool(torch.cuda.is_available()))
    try:
        print('CXX11 ABI:', bool(torch._C._GLIBCXX_USE_CXX11_ABI))
    except Exception:
        pass
    try:
        py_tag = f'cp{sys.version_info.major}{sys.version_info.minor}'
        torch_v = str(getattr(torch, '__version__', 'unknown')).split('+')[0]
        cuda_v = getattr(torch.version, 'cuda', None)
        cu_tag = 'cpu' if not cuda_v else f\"cu{cuda_v.replace('.', '')}\"
        cxx11 = None
        try:
            cxx11 = bool(torch._C._GLIBCXX_USE_CXX11_ABI)
        except Exception:
            pass
        print('Wheel tag hints:', f'python={py_tag}', f'torch={torch_v}', f'cuda={cu_tag}', f'cxx11abi={cxx11}')
    except Exception:
        pass
    if torch.cuda.is_available():
        n = torch.cuda.device_count()
        print('CUDA devices:', n)
        for i in range(n):
            name = torch.cuda.get_device_name(i)
            cc = '.'.join(map(str, torch.cuda.get_device_capability(i)))
            print(f'  - [{i}] {name} (cc={cc})')
else:
    print('Torch: import failed:', torch_err)

if tf_err is None:
    print('Transformers:', getattr(transformers, '__version__', 'unknown'))
else:
    print('Transformers: import failed:', tf_err)

flash_attn, fa_err = _safe_import('flash_attn')
if fa_err is None:
    print('flash_attn: installed')
else:
    print('flash_attn: not installed')
" || true

if command -v nvidia-smi >/dev/null 2>&1; then
  echo ""
  echo "nvidia-smi:"
  nvidia-smi -L || true
fi

if command -v nvcc >/dev/null 2>&1; then
  echo ""
  echo "nvcc:"
  nvcc --version | tail -n 1 || true
else
  echo ""
  echo "nvcc: not found (CUDA toolkit not detected in PATH)"
fi

if command -v gcc >/dev/null 2>&1; then
  echo ""
  echo "gcc:"
  gcc --version | head -n 1 || true
fi

echo ""
echo "FlashAttention install tips:"
echo "  - Try source build:"
echo "      conda run -n ${CONDA_ENV_NAME} python -m pip install flash-attn --no-build-isolation"
echo "  - If build fails, use a prebuilt wheel matching your Python/Torch/CUDA/CXX11 ABI:"
echo "      https://github.com/Dao-AILab/flash-attention/releases"

echo ""
echo "==========================================="
echo "✓ Done!"
echo "==========================================="
echo ""
echo "Usage:"
echo "  conda activate ${CONDA_ENV_NAME}"
echo ""
