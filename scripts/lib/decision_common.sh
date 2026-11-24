#!/bin/bash
# The server of a decision model, shared by run_decision_queue.sh and repeat_timing.sh; sourced after lib/common.sh,
# never executed. The caller sets IMAGE (the llama.cpp server image), CONTAINER (the container name), CONTEXT (context
# per request), UBATCH (physical batch, which must exceed the longest input) and RUN_DIR.

# start_decision_server GGUF PARALLEL: start the server in a container, wait until it answers and keep its log in
# server_p<PARALLEL>.log. A server that does not come up writes FAILED with the error from its log and returns 1.
start_decision_server() {
  local gguf=$1 parallel=$2 ok=0
  mark "load_p${parallel}_start"
  docker_server "$CONTAINER" "$IMAGE" "$gguf" "$CONTEXT" "$parallel" -b "$UBATCH" -ub "$UBATCH"
  wait_for_server "http://127.0.0.1:$DTG_SERVER_PORT" "$DTG_SERVER_WAIT_TICKS" "$DTG_SERVER_WAIT_INTERVAL" \
    container_running "$CONTAINER" && ok=1
  mark "load_p${parallel}_end"
  record_server_pid "p$parallel" "$(container_pid "$CONTAINER")"
  docker logs "$CONTAINER" > "$RUN_DIR/server_p$parallel.log" 2>&1
  if [ "$ok" != 1 ]; then
    echo "server did not come up (parallel $parallel): $(grep -m3 ' E \|error' "$RUN_DIR/server_p$parallel.log" | tr '\n' ' ')" > "$RUN_DIR/FAILED"
    return 1
  fi
}
