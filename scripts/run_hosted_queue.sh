#!/bin/bash
# Run a queue of hosted decision models through the router's decisions API, one model at a time.
#
# Usage: DTG_API_KEY_FILE=/path/to/key-file scripts/run_hosted_queue.sh [QUEUE]    (default: configs/decision_hosted.tsv)
#
# QUEUE lines: name, model slug. The key file holds the key (or KEY=value); it is read at run time and never
# printed or written. Paid models run accuracy (every item, DTG_ACCURACY_CONCURRENCY in parallel), cost_decision
# (the cost set, three repetitions r1 to r3, one request at a time) and throughput_decision (the cost set,
# DTG_THROUGHPUT_CONCURRENCY in parallel). A slug ending in :free has a daily quota of calls on the account, so
# it runs only accuracy, on the fixed sample in data/free_sample.jsonl, and waits for the next UTC day when the
# quota left does not cover the sample (at most DTG_FREE_QUOTA_MAX_WAITS days). A provider that refuses to
# receive an input for sensitive content counts as a refusal, not as an error.
#
# A model is done when results-hosted/<name>/OK exists (and late/OK for paid models when data/items-late.jsonl
# exists); done models are skipped. Requires GNU date.
#   DTG_API_KEY_FILE            file with the router key (required)
#   DTG_ROUTER_BASE_URL         router base URL (default: https://openrouter.ai/api)
#   DTG_HOSTED_DECISIONS_URL    decisions endpoint (default: <DTG_ROUTER_BASE_URL>/alpha/decisions)
#   DTG_ACCURACY_CONCURRENCY    parallel requests in the accuracy phase (default: 8)
#   DTG_THROUGHPUT_CONCURRENCY  parallel requests in the throughput phase (default: 8)
#   DTG_COST_REPEATS            repetitions of the one-at-a-time cost phase (default: 3)
#   DTG_FREE_QUOTA_MARGIN       calls kept in reserve when checking the free quota (default: 10)
#   DTG_FREE_QUOTA_MAX_WAITS    days to wait for the free quota before giving up on a model (default: 3)
set -u
# shellcheck source=lib/common.sh
. "$(dirname "${BASH_SOURCE[0]}")/lib/common.sh"
QUEUE=${1:-$DTG_CONFIG_DIR/decision_hosted.tsv}
export DTG_API_KEY_FILE=${DTG_API_KEY_FILE:?set DTG_API_KEY_FILE to the file with the router key}
URL=${DTG_HOSTED_DECISIONS_URL:-${DTG_ROUTER_BASE_URL:-https://openrouter.ai/api}/alpha/decisions}
ACCURACY_CONCURRENCY=${DTG_ACCURACY_CONCURRENCY:-8}
THROUGHPUT_CONCURRENCY=${DTG_THROUGHPUT_CONCURRENCY:-8}
COST_REPEATS=${DTG_COST_REPEATS:-3}
QUOTA_MARGIN=${DTG_FREE_QUOTA_MARGIN:-10}
QUOTA_MAX_WAITS=${DTG_FREE_QUOTA_MAX_WAITS:-3}
HOSTED_DIR=$DTG_WORK_DIR/results-hosted
LATE_ITEMS=$DATA_DIR/items-late.jsonl
[ -f "$QUEUE" ] || { echo "queue not found: $QUEUE" >&2; exit 2; }
mkdir -p "$HOSTED_DIR"

# hosted_phase PHASE INPUT CONCURRENCY OUT [WARMUP]
hosted_phase() {
  $DTG decision run --model "$slug" --items "$2" --concurrency "$3" --url "$URL" --phases-file "$RUN_DIR/phases.csv" \
    --phase "$1" --out "$4" --warmup "${5:-5}" >> "$RUN_DIR/measurement.log" 2>&1
}

# wait_for_quota NEEDED: wait for the next UTC day until the free quota covers NEEDED calls
wait_for_quota() {
  local waits=0
  while [ "$($DTG quota 2>/dev/null || echo 0)" -lt "$1" ]; do
    waits=$((waits + 1))
    [ "$waits" -le "$QUOTA_MAX_WAITS" ] || return 1
    echo "$name: free quota of the day does not cover $1 calls; waiting for the next UTC day"
    sleep $(($(date -u -d 'tomorrow 00:05' +%s) - $(date +%s)))
  done
}

total=$(queue_rows "$QUEUE" | grep -c .)
count=0
while read -r name slug <&3; do
  count=$((count + 1))
  RUN_DIR=$HOSTED_DIR/$name
  mkdir -p "$RUN_DIR"
  if [ -f "$RUN_DIR/OK" ]; then
    echo "already measured: $name"
  else
    echo "model $count/$total: $name ($slug)"
    date +%z > "$RUN_DIR/tz.txt"
    echo "$slug" > "$RUN_DIR/slug.txt"
    if [[ $slug == *:free ]]; then
      sample=$DATA_DIR/free_sample.jsonl
      if [ -f "$sample" ] && wait_for_quota $(($(grep -c . "$sample") + QUOTA_MARGIN)); then
        hosted_phase accuracy "$sample" "$ACCURACY_CONCURRENCY" "$RUN_DIR/accuracy.jsonl" 2
        $DTG decision reclassify "$RUN_DIR"/*.jsonl > /dev/null
        $DTG check "$RUN_DIR" "accuracy=$sample" > /dev/null || tail -3 "$RUN_DIR/measurement.log" >> "$RUN_DIR/FAILED"
      else
        echo "free sample $sample missing, or the free quota never covered it" > "$RUN_DIR/FAILED"
      fi
    else
      hosted_phase accuracy "$DATA_DIR/items.jsonl" "$ACCURACY_CONCURRENCY" "$RUN_DIR/accuracy.jsonl"
      checks=("accuracy=$DATA_DIR/items.jsonl")
      for repeat in $(seq 1 "$COST_REPEATS"); do
        hosted_phase "cost_decision_r$repeat" "$DATA_DIR/cost.jsonl" 1 "$RUN_DIR/cost_decision_r$repeat.jsonl"
        checks+=("cost_decision_r$repeat=$DATA_DIR/cost.jsonl")
      done
      hosted_phase throughput_decision "$DATA_DIR/cost.jsonl" "$THROUGHPUT_CONCURRENCY" "$RUN_DIR/throughput_decision.jsonl"
      checks+=("throughput_decision=$DATA_DIR/cost.jsonl")
      $DTG decision reclassify "$RUN_DIR"/*.jsonl > /dev/null
      $DTG check "$RUN_DIR" "${checks[@]}" > /dev/null || tail -3 "$RUN_DIR/measurement.log" >> "$RUN_DIR/FAILED"
    fi
    if [ -f "$RUN_DIR/OK" ]; then echo "measured: $name"
    else echo "FAILED $name: $(head -c 300 "$RUN_DIR/FAILED")"; fi
  fi
  if [[ $slug != *:free ]] && [ -f "$LATE_ITEMS" ] && [ ! -f "$RUN_DIR/late/OK" ]; then
    mkdir -p "$RUN_DIR/late"
    hosted_phase accuracy_late "$LATE_ITEMS" "$ACCURACY_CONCURRENCY" "$RUN_DIR/late/accuracy.jsonl"
    $DTG decision reclassify "$RUN_DIR/late/accuracy.jsonl" > /dev/null
    if $DTG check "$RUN_DIR/late" "accuracy=$LATE_ITEMS" > /dev/null; then echo "late items measured: $name"
    else echo "LATE-FAILED $name"; fi
  fi
done 3< <(queue_rows "$QUEUE")
echo "QUEUE-DONE"
