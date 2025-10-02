#!/usr/bin/env bash
set -euo pipefail

# 用法示例：
#   ./convert.sh --root-dir /path/to/astribot_s0_root -v
#   ./convert.sh --root-dir /path/to/astribot_s0_root --include-files --dry-run
#   ./convert.sh --root-dir /path/to/astribot_s0_root --inspect-index 123
#
# 说明：
# - 本脚本只做轻量包装，所有参数原样透传给同目录下的
#   convert_s0_lerobot_2_new.py。
# - 如需自定义 Python 解释器，可通过环境变量 PYTHON_BIN 覆盖，示例：
#     PYTHON_BIN=/home/user/miniconda3/envs/lerobot/bin/python ./convert.sh --help

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python}"

if ! command -v "$PYTHON_BIN" >/dev/null 2>&1; then
  echo "Error: 未找到 Python 解释器 '$PYTHON_BIN'，请设置 PYTHON_BIN 或确保 python 在 PATH 中" >&2
  exit 1
fi

exec "$PYTHON_BIN" -u "$SCRIPT_DIR/convert_s0_lerobot_2_new.py" "$@"


