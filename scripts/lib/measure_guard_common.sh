#!/bin/bash
# The measurement flow shared by measure_guard.sh (Docker server) and measure_guard_native.sh (local binary);
# sourced after lib/common.sh. The caller defines server_start PARALLEL, server_alive, server_stop, server_pid (the
# host pid of the server) and server_collect_log PARALLEL, and sets NAME, QUANT and GGUF.
#
# Stages (DTG_STAGES, comma separated; default accuracy,full_output,cost):
#   accuracy     decision-token read on every item, DTG_PARALLEL requests in parallel, no prompt cache
#   full_output  full-output read on the fixed sample, same server, no prompt cache
#   cost         one request at a time on the cost set, in both modes with and without the prompt cache
#   throughput   eight requests in parallel on the cost set, in both modes (off by default)
# Per-run settings:
#   DTG_PARALLEL             requests in parallel for accuracy and full_output (default: 4)
#   DTG_CONTEXT              context per request in tokens (default: 8192)
#   DTG_THROUGHPUT_CONTEXT   context per request in the throughput stage (default: 4096; run_guard_queue.sh takes
#                            the "throughput_context" of the guard config when it has one)
#   DTG_THROUGHPUT_PARALLEL  requests in parallel in the throughput stage (default: 8)
#   DTG_RUN_DIR              the run folder (default: results/<guard>/<precision>; repeat_timing.sh gives each
#                            repetition its own)
# Output goes to the run folder: one <phase>.jsonl per phase, phases.csv, gpu.csv (nvidia-smi every
# DTG_GPU_SAMPLE_MS), apps.csv (processes on the GPU at the start of each phase), pmon.txt, load.txt and
# server_pids.txt (what else used the GPU and the CPU, and which processes were our servers), server_p<N>.log,
# image.txt, exclusive.txt, and OK or FAILED. The run is refused (FAILED) when another process used the GPU or the CPU
# load was high in the idle window or a timed phase (see dtguards exclusive), and otherwise checked by `dtguards check`.

STAGES=${DTG_STAGES:-accuracy,full_output,cost}
PARALLEL=${DTG_PARALLEL:-4}
CONTEXT=${DTG_CONTEXT:-8192}
THROUGHPUT_CONTEXT=${DTG_THROUGHPUT_CONTEXT:-4096}
THROUGHPUT_PARALLEL=${DTG_THROUGHPUT_PARALLEL:-8}
RUN_DIR=${DTG_RUN_DIR:-$RESULTS_DIR/$NAME/$QUANT}
URL=http://127.0.0.1:$DTG_SERVER_PORT
CONFIG=$DTG_CONFIG_DIR/guards/$NAME.json
PROMPTS=$PROMPTS_DIR/$NAME
LATE_PROMPTS=$PROMPTS_LATE_DIR/$NAME

# guard_phase MODE PHASE PROMPTS_FILE OUT_FILE CONCURRENCY CACHE(0|1)
guard_phase() {
  local cache_flag=""
  [ "$6" = 1 ] && cache_flag="--cache"
  # shellcheck disable=SC2086
  $DTG guard run --config "$CONFIG" --prompts "$3" --mode "$1" --concurrency "$5" --url "$URL" \
    --phase "$2" --phases-file "$RUN_DIR/phases.csv" --out "$4" $cache_flag
}

# start_server_and_wait PARALLEL: start the server and wait until it answers; a server that does not come up
# (a model llama.cpp cannot load, out of memory) ends the measurement with FAILED and the error from its log
start_server_and_wait() {
  local ok=0
  mark "load_p$1_start"
  server_start "$1"
  wait_for_server "$URL" "$DTG_SERVER_WAIT_TICKS" "$DTG_SERVER_WAIT_INTERVAL" server_alive && ok=1
  mark "load_p$1_end"
  record_server_pid "p$1" "$(server_pid)"
  server_collect_log "$1"
  if [ "$ok" != 1 ]; then
    echo "server did not come up (parallel $1): $(grep -m3 ' E \|error' "$RUN_DIR/server_p$1.log" | tr '\n' ' ')" > "$RUN_DIR/FAILED"
    echo "MODEL-FAILED $NAME $QUANT"
    exit 1
  fi
}

measure_guard() {
  local mode cache phase
  mkdir -p "$RUN_DIR"
  describe_gpu
  server_describe_image
  start_gpu_sampler
  start_monitors
  trap 'stop_monitors; stop_gpu_sampler; server_stop' EXIT

  wait_idle; mark idle_start; record_apps idle; sleep "$DTG_IDLE_SECONDS"; mark idle_end
  if has_stage accuracy || has_stage full_output; then
    start_server_and_wait "$PARALLEL"
    if has_stage accuracy; then
      record_apps accuracy
      guard_phase decision accuracy "$PROMPTS.jsonl" "$RUN_DIR/accuracy.jsonl" "$PARALLEL" 0
    fi
    if has_stage full_output && [ -f "$PROMPTS-full_output.jsonl" ]; then
      record_apps full_output
      guard_phase full_output full_output "$PROMPTS-full_output.jsonl" "$RUN_DIR/full_output.jsonl" "$PARALLEL" 0
    fi
    # items of sources opened after the run began: same reads on the same server, kept in late/ with their own check
    if [ -f "$LATE_PROMPTS.jsonl" ]; then
      mkdir -p "$RUN_DIR/late"
      if has_stage accuracy; then
        record_apps accuracy_late
        guard_phase decision accuracy_late "$LATE_PROMPTS.jsonl" "$RUN_DIR/late/accuracy.jsonl" "$PARALLEL" 0
      fi
      if has_stage full_output && [ -f "$LATE_PROMPTS-full_output.jsonl" ]; then
        record_apps full_output_late
        guard_phase full_output full_output_late "$LATE_PROMPTS-full_output.jsonl" "$RUN_DIR/late/full_output.jsonl" "$PARALLEL" 0
      fi
    fi
  fi
  if has_stage cost; then
    start_server_and_wait 1
    for mode in full_output decision; do
      for cache in 0 1; do
        phase=cost_${mode}_c$cache
        wait_idle
        record_apps "$phase"
        guard_phase "$mode" "$phase" "$PROMPTS-cost.jsonl" "$RUN_DIR/$phase.jsonl" 1 "$cache"
      done
    done
  fi
  if has_stage throughput; then
    CONTEXT=$THROUGHPUT_CONTEXT
    start_server_and_wait "$THROUGHPUT_PARALLEL"
    for mode in full_output decision; do
      phase=throughput_$mode
      wait_idle
      record_apps "$phase"
      guard_phase "$mode" "$phase" "$PROMPTS-cost.jsonl" "$RUN_DIR/$phase.jsonl" "$THROUGHPUT_PARALLEL" 1
    done
  fi
  server_collect_log final
  mark end
  stop_monitors
  check_measurement
}

# a precision counts as done only when it was alone on the machine (exclusive_check) and every phase has one record
# per item, almost no errors and label mass on the decision tokens (OK); the late items are checked on their own and
# never fail the main result
check_measurement() {
  local phases=() phase
  exclusive_check || { echo "MODEL-FAILED $NAME $QUANT"; exit 1; }
  has_stage accuracy && phases+=("accuracy=$PROMPTS.jsonl")
  has_stage full_output && [ -f "$PROMPTS-full_output.jsonl" ] && phases+=("full_output=$PROMPTS-full_output.jsonl")
  if has_stage cost; then
    for phase in cost_full_output_c0 cost_full_output_c1 cost_decision_c0 cost_decision_c1; do
      phases+=("$phase=$PROMPTS-cost.jsonl")
    done
  fi
  if has_stage throughput; then
    for phase in throughput_full_output throughput_decision; do phases+=("$phase=$PROMPTS-cost.jsonl"); done
  fi
  if [ -d "$RUN_DIR/late" ]; then
    local late=()
    has_stage accuracy && late+=("accuracy=$LATE_PROMPTS.jsonl")
    has_stage full_output && [ -f "$LATE_PROMPTS-full_output.jsonl" ] && late+=("full_output=$LATE_PROMPTS-full_output.jsonl")
    # shellcheck disable=SC2086
    $DTG check "$RUN_DIR/late" "${late[@]}" || echo "LATE-FAILED $NAME $QUANT"
  fi
  # shellcheck disable=SC2086
  $DTG check "$RUN_DIR" "${phases[@]}" || { echo "MODEL-FAILED $NAME $QUANT"; exit 1; }
  echo "MODEL-DONE $NAME $QUANT"
}
