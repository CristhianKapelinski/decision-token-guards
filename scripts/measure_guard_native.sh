#!/bin/bash
# Measure one guard at one precision against a llama-server binary started on the host (no Docker).
#
# Usage: DTG_LLAMA_SERVER=/path/to/llama-server scripts/measure_guard_native.sh NAME QUANT GGUF_FILE
#
# Same stages, files and measurements as measure_guard.sh; build the binary at the commit of the image used
# elsewhere so the numbers are comparable (the version is written to image.txt).
#   DTG_LLAMA_SERVER   path of the llama-server binary, or of a wrapper script that execs it (required)
#   DTG_GPU_LAYERS     layers offloaded to the GPU, llama-server -ngl (default: 999)
set -u
[ $# -eq 3 ] || { echo "usage: $0 NAME QUANT GGUF_FILE" >&2; exit 2; }
NAME=$1 QUANT=$2 GGUF=$3
: "${DTG_LLAMA_SERVER:?set DTG_LLAMA_SERVER to the llama-server binary}"
# shellcheck source=lib/common.sh
. "$(dirname "${BASH_SOURCE[0]}")/lib/common.sh"
# shellcheck source=lib/measure_guard_common.sh
. "$(dirname "${BASH_SOURCE[0]}")/lib/measure_guard_common.sh"
SERVER_PID=""

server_start() {
  server_stop
  server_args "$CONTEXT" "$1"
  "$DTG_LLAMA_SERVER" -m "$GGUF" "${SERVER_ARGS[@]}" \
    --host 127.0.0.1 --port "$DTG_SERVER_PORT" > "$RUN_DIR/server_p$1.log" 2>&1 &
  SERVER_PID=$!
}
server_alive() { kill -0 "$SERVER_PID" 2>/dev/null; }
server_pid() { echo "$SERVER_PID"; }
server_stop() {
  if [ -n "$SERVER_PID" ]; then
    kill "$SERVER_PID" 2>/dev/null
    wait "$SERVER_PID" 2>/dev/null
  fi
  SERVER_PID=""
  return 0
}
server_collect_log() { return 0; }
server_describe_image() { "$DTG_LLAMA_SERVER" --version > "$RUN_DIR/image.txt" 2>&1; }

measure_guard
