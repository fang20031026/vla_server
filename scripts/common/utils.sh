#!/usr/bin/env bash
#
# Common utilities for shell scripts.
#

# Print a separator line.
log_separator() {
  echo "=========================================="
}

# Print script header with title.
log_header() {
  local title="$1"
  log_separator
  echo "$title"
  log_separator
}

# Print key-value pair if value is non-empty.
log_kv() {
  local key="$1"
  local value="$2"
  [[ -n "$value" ]] && printf "%-16s %s\n" "${key}:" "$value"
}

# Print footer after all tasks complete.
log_footer() {
  echo ""
  log_separator
  echo "All tasks completed!"
  log_separator
}

# Require a variable to be non-empty, exit with error if empty.
require_var() {
  local name="$1"
  local value="$2"
  [[ -n "$value" ]] || { echo "Error: --${name} is required" >&2; exit 1; }
}

# Require a directory to exist, exit with error if not found.
require_dir() {
  local path="$1"
  local desc="${2:-Directory}"
  [[ -d "$path" ]] || { echo "$desc not found: $path" >&2; exit 1; }
}

# Require a file to exist, exit with error if not found.
require_file() {
  local path="$1"
  local desc="${2:-File}"
  [[ -f "$path" ]] || { echo "$desc not found: $path" >&2; exit 1; }
}

# Resolve path with optional root_dir prefix and repo_id suffix.
resolve_path() {
  local path="$1"
  local root_dir="${2:-}"
  local repo_id="${3:-}"

  [[ -n "$root_dir" && "$path" != /* ]] && path="${root_dir%/}/$path"
  [[ -n "$repo_id" ]] && path="${path%/}/$repo_id"
  echo "$path"
}

# Run tasks in parallel batches.
# Usage: run_parallel_batches <parallel_count> <task_function> <args...>
# The task function receives each arg and runs in background.
run_parallel_batches() {
  local parallel="$1"
  local task_fn="$2"
  shift 2
  local args=("$@")

  local total=${#args[@]}
  [[ $total -eq 0 ]] && return 0

  log_separator
  echo "Total tasks: $total, Parallel: $parallel"
  log_separator
  echo ""

  local batch=0
  for ((i=0; i<total; i+=parallel)); do
    batch=$((batch + 1))
    local batch_end=$((i + parallel > total ? total : i + parallel))

    echo "[Batch $batch] Starting tasks $((i+1))-$batch_end of $total"

    for ((j=i; j<batch_end; j++)); do
      echo "  [$(date '+%H:%M:%S')] Starting: ${args[j]}"
      $task_fn "${args[j]}" &
    done

    wait
    echo "[Batch $batch] Completed"
    echo ""
  done

  log_footer
}
