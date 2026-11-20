#!/bin/bash
# Run a queue of decision models served by llama.cpp (/v1/systemone), one model at a time: download the official
# GGUF of each precision (SHA-256 checked against the published digest), measure it and delete the file.
#
# Usage: scripts/run_decision_queue.sh [QUEUE]       (default: configs/decision_local.tsv)
#
# QUEUE lines: name, GGUF repository, pinned revision, precisions (BF16,Q8_0,Q4_K_M) and the file-name prefix;
# the file downloaded is exactly <prefix><precision>.gguf, so the stock and mixed variants and the multimodal
# projector in the same repository are not fetched. A repository of - uses a GGUF already in gguf/<name>/
# (produced with `dtguards convert`).
#
# Phases per precision, each on its own server start: accuracy (every item, DTG_ACCURACY_CONCURRENCY in parallel),
# cost_decision (the cost set, one request at a time) and throughput_decision (the cost set,
# DTG_THROUGHPUT_CONCURRENCY in parallel). A precision is done when its folder has OK from `dtguards check`
# (one record per item, at most 2% errors); done precisions are skipped. A server that does not come up, or an
# incomplete phase, writes FAILED with the reason.
#   DTG_SERVER_IMAGE            llama.cpp server image (default: ghcr.io/ggml-org/llama.cpp:server-cuda)
#   DTG_DECISION_CONTEXT        context per request (default: 4096)
#   DTG_DECISION_UBATCH         physical batch -ub, which must exceed the longest input; the decision model reads
#                               the whole input in one batch (default: 3072)
#   DTG_ACCURACY_CONCURRENCY    parallel requests in the accuracy phase (default: 6)
#   DTG_THROUGHPUT_CONCURRENCY  parallel requests in the throughput phase (default: 8)
#   DTG_KEEP_GGUF               1 keeps each GGUF after its measurement (default: 0)
set -u
# shellcheck source=lib/common.sh
. "$(dirname "${BASH_SOURCE[0]}")/lib/common.sh"
QUEUE=${1:-$DTG_CONFIG_DIR/decision_local.tsv}
IMAGE=${DTG_SERVER_IMAGE:-ghcr.io/ggml-org/llama.cpp:server-cuda}
CONTEXT=${DTG_DECISION_CONTEXT:-4096}
UBATCH=${DTG_DECISION_UBATCH:-3072}
ACCURACY_CONCURRENCY=${DTG_ACCURACY_CONCURRENCY:-6}
THROUGHPUT_CONCURRENCY=${DTG_THROUGHPUT_CONCURRENCY:-8}
LATE_ITEMS=$DATA_DIR/items-late.jsonl
# the three phases, each with its own server start: name, requests in parallel, input file
PHASES=(accuracy cost_decision throughput_decision)
CONCURRENCY=("$ACCURACY_CONCURRENCY" 1 "$THROUGHPUT_CONCURRENCY")
INPUTS=("$DATA_DIR/items.jsonl" "$DATA_DIR/cost.jsonl" "$DATA_DIR/cost.jsonl")
[ -f "$QUEUE" ] || { echo "queue not found: $QUEUE" >&2; exit 2; }
mkdir -p "$RESULTS_DIR" "$GGUF_DIR"
CONTAINER=""
# an interrupted queue leaves neither the GPU sampler nor the server running
trap 'stop_gpu_sampler; [ -n "$CONTAINER" ] && docker rm -f "$CONTAINER" >/dev/null 2>&1' EXIT

precision_done() {
  [ -f "$1/OK" ] && { [ ! -f "$LATE_ITEMS" ] || [ -f "$1/late/OK" ]; }
}

total=$(queue_rows "$QUEUE" | grep -c .)
count=0
while read -r name repo revision precisions prefix <&3; do
  [ -n "$prefix" ] || { echo "MISSING file-name prefix: $name"; continue; }
  count=$((count + 1))
  echo "model $count/$total: $name ($precisions)"
  for quant in ${precisions//,/ }; do
    RUN_DIR=$RESULTS_DIR/$name/$quant
    if precision_done "$RUN_DIR"; then echo "already measured: $name $quant"; continue; fi
    mkdir -p "$RUN_DIR" "$GGUF_DIR/$name"
    if [ "$repo" != "-" ]; then
      $DTG download "$repo" "$revision" "$GGUF_DIR/$name" "$prefix$quant.gguf" > "$RUN_DIR/download.log" 2>&1 \
        || { echo "FAILED download $name $quant"; continue; }
    fi
    gguf=$GGUF_DIR/$name/$prefix$quant.gguf
    [ -f "$gguf" ] || { echo "MISSING file $gguf"; continue; }
    sha256sum "$gguf" > "$RUN_DIR/sha256.txt"
    CONTAINER=decision-$name-$quant
    describe_gpu
    docker image inspect "$IMAGE" --format '{{.Id}} {{.Created}} {{json .RepoDigests}}' > "$RUN_DIR/image.txt"
    start_gpu_sampler
    wait_gpu_idle; mark idle_start; sleep "$DTG_IDLE_SECONDS"; mark idle_end
    started=1
    for index in 0 1 2; do
      phase=${PHASES[$index]} parallel=${CONCURRENCY[$index]} items=${INPUTS[$index]}
      mark "load_p${parallel}_start"
      docker_server "$CONTAINER" "$IMAGE" "$gguf" "$CONTEXT" "$parallel" -b "$UBATCH" -ub "$UBATCH"
      ok=0
      wait_for_server "http://127.0.0.1:$DTG_SERVER_PORT" "$DTG_SERVER_WAIT_TICKS" "$DTG_SERVER_WAIT_INTERVAL" \
        container_running "$CONTAINER" && ok=1
      mark "load_p${parallel}_end"
      docker logs "$CONTAINER" > "$RUN_DIR/server_p$parallel.log" 2>&1
      if [ "$ok" != 1 ]; then
        echo "server did not come up (parallel $parallel): $(grep -m3 ' E \|error' "$RUN_DIR/server_p$parallel.log" | tr '\n' ' ')" > "$RUN_DIR/FAILED"
        started=0
        break
      fi
      # timed phases start on an idle GPU, as the guards' do; without the wait the cost phase began a second or two
      # after the accuracy phase, with the GPU still at full load
      [ "$phase" = accuracy ] || wait_gpu_idle
      record_apps "$phase"
      $DTG decision run --model "$name" --items "$items" --concurrency "$parallel" \
        --url "http://127.0.0.1:$DTG_SERVER_PORT/v1/systemone" --phases-file "$RUN_DIR/phases.csv" \
        --phase "$phase" --out "$RUN_DIR/$phase.jsonl" >> "$RUN_DIR/measurement.log" 2>&1
      # items of sources opened after the run began: same read on the same server, kept in late/
      if [ "$phase" = accuracy ] && [ -f "$LATE_ITEMS" ]; then
        mkdir -p "$RUN_DIR/late"
        $DTG decision run --model "$name" --items "$LATE_ITEMS" --concurrency "$parallel" \
          --url "http://127.0.0.1:$DTG_SERVER_PORT/v1/systemone" --phases-file "$RUN_DIR/phases.csv" \
          --phase accuracy_late --out "$RUN_DIR/late/accuracy.jsonl" >> "$RUN_DIR/measurement.log" 2>&1
      fi
    done
    docker rm -f "$CONTAINER" >/dev/null 2>&1
    CONTAINER=""
    stop_gpu_sampler
    mark end
    if [ "$started" = 1 ]; then
      if [ -d "$RUN_DIR/late" ]; then
        $DTG check "$RUN_DIR/late" "accuracy=$LATE_ITEMS" > /dev/null || echo "LATE-FAILED $name $quant"
      fi
      $DTG check "$RUN_DIR" "accuracy=$DATA_DIR/items.jsonl" "cost_decision=$DATA_DIR/cost.jsonl" \
        "throughput_decision=$DATA_DIR/cost.jsonl" > /dev/null || tail -3 "$RUN_DIR/measurement.log" >> "$RUN_DIR/FAILED"
    fi
    if [ -f "$RUN_DIR/OK" ]; then echo "measured: $name $quant"
    else echo "FAILED $name $quant: $(head -c 300 "$RUN_DIR/FAILED")"; fi
    # only this precision's file goes; the other precisions of the model may be waiting in the folder
    if [ "${DTG_KEEP_GGUF:-0}" != 1 ] && [ -f "$gguf" ]; then rm -f -- "$gguf"; fi
  done
done 3< <(queue_rows "$QUEUE")
echo "QUEUE-DONE"
