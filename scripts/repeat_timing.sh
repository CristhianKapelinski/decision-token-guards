#!/bin/bash
# Repeat the timed phases of one model at one precision, to see how much latency and throughput move from one run to
# the next on the same machine. A repetition measures no accuracy and no full output on the items: only the cost
# (one request at a time) and, for guards at Q8_0, the throughput (8 in parallel). Everything else is the protocol of
# the normal measurement: an idle window on an idle machine, a new server for each stage, the warm-up calls of every
# phase, a wait for an idle GPU and a quiet CPU before each timed phase, and the refusal of a run that was not alone on
# the machine (dtguards exclusive).
#
# Usage: DTG_REPETITION=N scripts/repeat_timing.sh KIND NAME QUANT GGUF_FILE
#
#   KIND    guard     the phases cost_full_output_c0, cost_full_output_c1, cost_decision_c0 and cost_decision_c1 (the
#                     two reads, prompt cache off and on) and, when QUANT is Q8_0, throughput_full_output and
#                     throughput_decision; the server is a container (measure_guard.sh) or, when DTG_LLAMA_SERVER
#                     is set, the local binary (measure_guard_native.sh)
#           decision  the phase cost_decision of a decision model served by a container, like run_decision_queue.sh
#
# Output: DTG_WORK_DIR/repetitions/<name>/<precision>/r<NN>/ with NN the repetition number DTG_REPETITION (default 1,
# written with two digits): the files of the normal run folder for the phases above, sha256.txt (the digest of the
# weights) and OK or FAILED. A repetition whose folder has OK is skipped. The records of a refused repetition (FAILED
# for another process on the machine) stay in the folder, and measuring again in the same folder would be refused
# again, so run_timing_repetitions.sh moves the folder aside and measures in a new one.
# The settings are those of the normal measurement (see lib/common.sh, measure_guard_common.sh and
# run_decision_queue.sh); the context of a guard comes from "context" and "throughput_context" of its config.
set -u
usage() { echo "usage: DTG_REPETITION=N $0 guard|decision NAME QUANT GGUF_FILE" >&2; exit 2; }
[ $# -eq 4 ] || usage
KIND=$1 NAME=$2 QUANT=$3 GGUF=$4
# shellcheck source=lib/common.sh
. "$(dirname "${BASH_SOURCE[0]}")/lib/common.sh"
# shellcheck source=lib/decision_common.sh
. "$(dirname "${BASH_SOURCE[0]}")/lib/decision_common.sh"
REPETITION=$(printf '%02d' "${DTG_REPETITION:-1}") || usage
RUN_DIR=$DTG_WORK_DIR/repetitions/$NAME/$QUANT/r$REPETITION
if [ -f "$RUN_DIR/OK" ]; then echo "already measured: $NAME $QUANT r$REPETITION"; exit 0; fi
mkdir -p "$RUN_DIR"
sha256sum "$GGUF" > "$RUN_DIR/sha256.txt"

repeat_guard() {
  local config=$DTG_CONFIG_DIR/guards/$NAME.json stages=cost measure
  [ "$QUANT" = Q8_0 ] && stages=cost,throughput
  measure=$(dirname "${BASH_SOURCE[0]}")/measure_guard.sh
  [ -n "${DTG_LLAMA_SERVER:-}" ] && measure=$(dirname "${BASH_SOURCE[0]}")/measure_guard_native.sh
  local context throughput_context
  context=$(json_number "$config" context)
  throughput_context=$(json_number "$config" throughput_context)
  DTG_RUN_DIR=$RUN_DIR DTG_STAGES=$stages DTG_CONTEXT=${context:-${DTG_DEFAULT_CONTEXT:-6144}} \
    DTG_THROUGHPUT_CONTEXT=${throughput_context:-${DTG_THROUGHPUT_CONTEXT:-4096}} \
    bash "$measure" "$NAME" "$QUANT" "$GGUF"
}

repeat_decision() {
  IMAGE=${DTG_SERVER_IMAGE:-ghcr.io/ggml-org/llama.cpp:server-cuda}
  CONTEXT=${DTG_DECISION_CONTEXT:-4096}
  UBATCH=${DTG_DECISION_UBATCH:-3072}
  CONTAINER=repeat-$NAME-$QUANT
  trap 'stop_monitors; stop_gpu_sampler; docker rm -f "$CONTAINER" >/dev/null 2>&1' EXIT
  describe_gpu
  docker image inspect "$IMAGE" --format '{{.Id}} {{.Created}} {{json .RepoDigests}}' > "$RUN_DIR/image.txt"
  start_gpu_sampler
  start_monitors
  wait_idle; mark idle_start; sleep "$DTG_IDLE_SECONDS"; mark idle_end
  start_decision_server "$GGUF" 1 || { echo "MODEL-FAILED $NAME $QUANT"; exit 1; }
  wait_idle
  record_apps cost_decision
  $DTG decision run --model "$NAME" --items "$DATA_DIR/cost.jsonl" --concurrency 1 \
    --url "http://127.0.0.1:$DTG_SERVER_PORT/v1/systemone" --phases-file "$RUN_DIR/phases.csv" \
    --phase cost_decision --out "$RUN_DIR/cost_decision.jsonl" >> "$RUN_DIR/measurement.log" 2>&1
  docker rm -f "$CONTAINER" >/dev/null 2>&1
  stop_gpu_sampler
  mark end
  stop_monitors
  exclusive_check || { echo "MODEL-FAILED $NAME $QUANT"; exit 1; }
  $DTG check "$RUN_DIR" "cost_decision=$DATA_DIR/cost.jsonl" > /dev/null \
    || { tail -3 "$RUN_DIR/measurement.log" >> "$RUN_DIR/FAILED"; echo "MODEL-FAILED $NAME $QUANT"; exit 1; }
  echo "MODEL-DONE $NAME $QUANT"
}

case $KIND in
  guard) repeat_guard ;;
  decision) repeat_decision ;;
  *) usage ;;
esac
