#!/usr/bin/env bash
set -euo pipefail

print_usage() {
cat <<'EOF'
用法:
  lerobot/data_convert_scripts/s1_merge.sh \
    -i DIR1,DIR2[,DIR3...] \
    -o OUT_DIR \
    [--chunk-size N] [--max-workers M] [--repo-id NAME] [--root ROOT_DIR]

示例:
  lerobot/data_convert_scripts/s1_merge.sh -i /data/A,/data/B -o /data/merged --chunk-size 1000 --max-workers 20 --repo-id lerobot_so3_data_30hz

提示:
  --repo-id 默认值为 lerobot_so3_data_30hz；如不想追加，可传 -r ''

说明:
  本脚本调用 Python 模块 lerobot.data_convert_scripts.merge_split_datasets
  将多个 LeRobot 数据集合并为统一的数据集目录结构。
EOF
}

if [[ $# -eq 0 ]]; then
  print_usage
  exit 1
fi

INPUT_DIR_LIST=()
OUTPUT_DIR=""
CHUNK_SIZE=1000
MAX_WORKERS=20
REPO_ID="lerobot_so3_data_30hz"
ROOT_DIR=""

while [[ $# -gt 0 ]]; do
  case "$1" in
    -i|--input-dirs)
      VAL=${2:-}
      if [[ -z "$VAL" || "$VAL" == -* ]]; then
        echo "错误: -i/--input-dirs 需要参数" >&2
        print_usage
        exit 1
      fi
      # 支持逗号分隔，允许逗号后有空格
      IFS=',' read -r -a __TMP_DIRS <<< "$VAL"
      for d in "${__TMP_DIRS[@]}"; do
        d_trimmed=$(printf "%s" "$d" | xargs)
        [[ -z "$d_trimmed" ]] || INPUT_DIR_LIST+=("$d_trimmed")
      done
      shift 2
      ;;
    -o|--output-dir)
      OUTPUT_DIR=${2:-}
      shift 2
      ;;
    --chunk-size)
      CHUNK_SIZE=${2:-}
      shift 2
      ;;
    --max-workers)
      MAX_WORKERS=${2:-}
      shift 2
      ;;
    --root)
      ROOT_DIR=${2:-}
      shift 2
      ;;
    -r|--repo-id)
      REPO_ID=${2:-}
      shift 2
      ;;
    -h|--help)
      print_usage
      exit 0
      ;;
    *)
      # 兼容 "-i A, B" 未加引号导致的分词，以及将裸路径视为追加的输入目录
      if [[ "$1" == -* ]]; then
        echo "未知参数: $1" >&2
        print_usage
        exit 1
      else
        INPUT_DIR_LIST+=("$(printf "%s" "$1" | xargs)")
        shift
        continue
      fi
      ;;
  esac
done

if [[ ${#INPUT_DIR_LIST[@]} -eq 0 || -z "$OUTPUT_DIR" ]]; then
  echo "错误: 必须提供 --input-dirs 与 --output-dir" >&2
  print_usage
  exit 1
fi

# 如提供 root，则将 -i 收集的相对路径统一拼接为 ROOT_DIR/路径
if [[ -n "$ROOT_DIR" ]]; then
  __TMP_LIST=()
  for d in "${INPUT_DIR_LIST[@]}"; do
    d_trimmed=$(printf "%s" "$d" | xargs)
    if [[ -z "$d_trimmed" ]]; then
      continue
    fi
    if [[ "$d_trimmed" == /* ]]; then
      # 绝对路径保持不变
      __TMP_LIST+=("$d_trimmed")
    else
      # 相对路径与 ROOT_DIR 拼合
      __TMP_LIST+=("${ROOT_DIR%/}/$d_trimmed")
    fi
  done
  INPUT_DIR_LIST=("${__TMP_LIST[@]}")
fi

# 如提供 repo-id，则为每个输入目录与输出目录追加 "/$REPO_ID"
if [[ -n "$REPO_ID" ]]; then
  __TMP_LIST=()
  for d in "${INPUT_DIR_LIST[@]}"; do
    __TMP_LIST+=("${d%/}/$REPO_ID")
  done
  INPUT_DIR_LIST=("${__TMP_LIST[@]}")
  OUTPUT_DIR="${OUTPUT_DIR%/}/$REPO_ID"
fi

# 校验输入目录存在
for d in "${INPUT_DIR_LIST[@]}"; do
  d_trimmed=$(printf "%s" "$d" | xargs)
  if [[ ! -d "$d_trimmed" ]]; then
    echo "错误: 输入目录不存在: $d_trimmed" >&2
    exit 1
  fi
done

# 解析 Python 解释器
if command -v python3 >/dev/null 2>&1; then
  PYTHON=python3
elif command -v python >/dev/null 2>&1; then
  PYTHON=python
else
  echo "未找到 python3/python，请先安装 Python" >&2
  exit 1
fi

# 切换到项目根目录，保证 -m 方式可用
SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
PROJECT_ROOT=$(realpath "$SCRIPT_DIR/../..")
cd "$PROJECT_ROOT"

INPUT_DIRS_JOINED=$(printf "%s," "${INPUT_DIR_LIST[@]}")
INPUT_DIRS_JOINED=${INPUT_DIRS_JOINED%,}

echo "[INFO] 合并数据集: $INPUT_DIRS_JOINED"
echo "[INFO] 输出目录: $OUTPUT_DIR"
echo "[INFO] chunk-size=$CHUNK_SIZE, max-workers=$MAX_WORKERS"
if [[ -n "$REPO_ID" ]]; then
  echo "[INFO] repo-id 已追加到路径: $REPO_ID"
fi

exec "$PYTHON" -m lerobot.data_convert_scripts.merge_split_datasets \
  --dataset-dirs "$INPUT_DIRS_JOINED" \
  --output-dir "$OUTPUT_DIR" \
  --chunk-size "$CHUNK_SIZE" \
  --max-workers "$MAX_WORKERS"


