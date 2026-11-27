#!/bin/bash
# Repeat the timed phases of one model at one precision, to see how much latency and throughput move from one run to
# the next on the same machine. A repetition measures no accuracy and no full output on the items: only the cost
# (one request at a time) and, for guards at Q8_0, the throughput (8 in parallel). Everything else is the protocol of
# the normal measurement: an idle window on an idle machine, a new server for each stage, the warm-up calls of every
# phase, a wait for an idle GPU and a quiet CPU before each timed phase, and the refusal of a run that was not alone on
# the machine (dtguards exclusive).
#
# Usage: DTG_REPETITION=N [DTG_EXPECTED_SHA256=DIGEST] scripts/repeat_timing.sh KIND NAME QUANT GGUF_FILE
#
#   KIND    guard     the phases cost_full_output_c0, cost_full_output_c1, cost_decision_c0 and cost_decision_c1 (the
#                     two reads, prompt cache off and on) and, when QUANT is Q8_0, throughput_full_output and
#                     throughput_decision; the server is a container (measure_guard.sh) or, when DTG_LLAMA_SERVER
#                     is set, the local binary (measure_guard_native.sh)
#           decision  the phase cost_decision of a decision model served by a container, like run_decision_queue.sh
#
# Output: DTG_WORK_DIR/repetitions/<name>/<precision>/r<NN>/ with NN the repetition number DTG_REPETITION (default 1,
# written with two digits): the files of the normal run folder for the phases above, sha256.txt and sha256_after.txt
# (the digest of the weights before measuring and after the phases) and OK or FAILED. A repetition whose folder has OK
# is skipped. The records of a refused repetition (FAILED for another process on the machine) stay in the folder, and
# measuring again in the same folder would be refused again, so run_timing_repetitions.sh moves the folder aside and
# measures in a new one.
# The weights must be those of the original measurement: with DTG_EXPECTED_SHA256 set to its digest, the page cache of
# the GGUF file is dropped and its SHA-256 compared before measuring and again after the phases, and a repetition
# whose digest differs in either read is refused like the others (FAILED with the reason, no OK, MODEL-FAILED), so
# that the caller measures it again. Without DTG_EXPECTED_SHA256 the digests are only recorded.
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

# The weights must be those of the original measurement. A fault in a memory module can flip bits in the page cache
# while the file on the disk is right, so every read of the digest starts by discarding the cache of the file.
# DTG_EXPECTED_SHA256 is that digest (run_timing_repetitions.sh gives it); without it the digests are only recorded.
EXPECTED_SHA256=${DTG_EXPECTED_SHA256:-}

# weights_digest FILE_NAME: drop the cache of the weights, write their sha256sum line to FILE_NAME in the run folder
# and print the digest
weights_digest() {
  dd if="$GGUF" iflag=nocache count=0 status=none
  sha256sum "$GGUF" > "$RUN_DIR/$1"
  awk 'NR == 1 {print $1}' "$RUN_DIR/$1"
}

# weights_differ WHEN DIGEST: refuse the repetition like the other refusals, with the reason in FAILED and no OK
weights_differ() {
  echo "weights differ from the original measurement ($1): expected $EXPECTED_SHA256, read ${2:-no file}" >> "$RUN_DIR/FAILED"
  rm -f "$RUN_DIR/OK"
  echo "SHA256-DIFFERENT $NAME $QUANT: expected $EXPECTED_SHA256, read ${2:-no file} ($1)"
  echo "MODEL-FAILED $NAME $QUANT"
}

# check_weights_after: the weights read again once the phases are over, in sha256_after.txt; 1 when they differ
check_weights_after() {
  local after
  after=$(weights_digest sha256_after.txt)
  if [ -n "$EXPECTED_SHA256" ] && [ "$after" != "$EXPECTED_SHA256" ]; then
    weights_differ "after the phases" "$after"
    return 1
  fi
}

before=$(weights_digest sha256.txt)
if [ -n "$EXPECTED_SHA256" ] && [ "$before" != "$EXPECTED_SHA256" ]; then
  weights_differ "before measuring" "$before"
  exit 1
fi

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
  stop_monitors
  docker rm -f "$CONTAINER" >/dev/null 2>&1
  stop_gpu_sampler
  mark end
  exclusive_check || { echo "MODEL-FAILED $NAME $QUANT"; exit 1; }
  $DTG check "$RUN_DIR" "cost_decision=$DATA_DIR/cost.jsonl" > /dev/null \
    || { tail -3 "$RUN_DIR/measurement.log" >> "$RUN_DIR/FAILED"; echo "MODEL-FAILED $NAME $QUANT"; exit 1; }
  echo "MODEL-DONE $NAME $QUANT"
}

case $KIND in
  guard) repeat_guard ;;
  decision) (repeat_decision) ;;
  *) usage ;;
esac
status=$?
check_weights_after || status=1
exit "$status"
