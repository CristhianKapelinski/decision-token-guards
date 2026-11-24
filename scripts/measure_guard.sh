#!/bin/bash
# Measure one guard at one precision against a llama-server that runs alone in a Docker container.
#
# Usage: scripts/measure_guard.sh NAME QUANT GGUF_FILE
#
# The stages, run folder and per-run settings are described in lib/measure_guard_common.sh; the shared
# variables (DTG, DTG_WORK_DIR, DTG_SERVER_PORT, GPU checks) in lib/common.sh. Specific to this script:
#   DTG_SERVER_IMAGE   llama.cpp server image, pin it by digest for a reproducible run
#                      (default: ghcr.io/ggml-org/llama.cpp:server-cuda)
#   DTG_DOCKER_GPUS    value of docker --gpus (default: all; empty to run on the CPU)
#   DTG_GPU_LAYERS     layers offloaded to the GPU, llama-server -ngl (default: 999)
set -u
[ $# -eq 3 ] || { echo "usage: $0 NAME QUANT GGUF_FILE" >&2; exit 2; }
NAME=$1 QUANT=$2 GGUF=$3
# shellcheck source=lib/common.sh
. "$(dirname "${BASH_SOURCE[0]}")/lib/common.sh"
# shellcheck source=lib/measure_guard_common.sh
. "$(dirname "${BASH_SOURCE[0]}")/lib/measure_guard_common.sh"
IMAGE=${DTG_SERVER_IMAGE:-ghcr.io/ggml-org/llama.cpp:server-cuda}
CONTAINER=guard-$NAME-$QUANT

server_start() { docker_server "$CONTAINER" "$IMAGE" "$GGUF" "$CONTEXT" "$1"; }
server_alive() { container_running "$CONTAINER"; }
server_pid() { container_pid "$CONTAINER"; }
server_stop() { docker rm -f "$CONTAINER" >/dev/null 2>&1; }
server_collect_log() {
  if [ "$1" = final ]; then docker logs "$CONTAINER" >> "$RUN_DIR/server_final.log" 2>&1
  else docker logs "$CONTAINER" > "$RUN_DIR/server_p$1.log" 2>&1; fi
}
server_describe_image() {
  docker image inspect "$IMAGE" --format '{{.Id}} {{.Created}} {{json .RepoDigests}}' > "$RUN_DIR/image.txt"
}

measure_guard
