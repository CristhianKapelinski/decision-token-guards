#!/bin/bash
# Shared settings and helpers for the measurement scripts; sourced, never executed.
#
# Every host-specific value is an environment variable with a default. Paths follow one layout under
# DTG_WORK_DIR:
#   data/            items.jsonl, cost.jsonl, items-late.jsonl, free_sample.jsonl (see `dtguards datasets build`)
#   prompts/         <guard>.jsonl, <guard>-full_output.jsonl, <guard>-cost.jsonl (see `dtguards prompts build`)
#   prompts-late/    the same files for the late items (optional)
#   gguf/            model files, deleted after each measurement unless DTG_KEEP_GGUF=1
#   results/         one folder per guard and precision (results-hosted/ for the hosted decision models)
#
# DTG                       command that runs the CLI; may be several words, e.g. "uv run dtguards" (default: dtguards,
#                           or "$DTG_PYTHON -m dtguards" when DTG_PYTHON is set)
# DTG_PYTHON                interpreter that runs the CLI when DTG is unset: a path or a wrapper script, for a
#                           machine where the interpreter cannot be started directly (default: unset)
# DTG_NVIDIA_SMI            nvidia-smi command or wrapper script, for a machine where the GPU is read some other
#                           way (default: nvidia-smi); the samplers (the -lms sampling and pmon) are stopped by
#                           their pid, so a wrapper must exec nvidia-smi, and it must pass pmon through for the
#                           exclusive-use check (see DTG_EXCLUSIVE_CHECK)
# DTG_WORK_DIR              root of the layout above (default: ./runs)
# DTG_CONFIG_DIR            guard configs and queue lists (default: <repo>/configs)
# DTG_SERVER_PORT           local port of llama-server (default: 8097)
# DTG_SERVER_WAIT_TICKS     health checks before a server that does not come up is declared failed (default: 900)
# DTG_SERVER_WAIT_INTERVAL  seconds between health checks (default: 0.5)
# DTG_IDLE_SECONDS          idle baseline before the first phase (default: 20)
# DTG_GPU_SAMPLE_MS         nvidia-smi sampling interval in milliseconds (default: 200)
# DTG_GPU_IDLE_MAX_UTIL     utilization (percent) the GPU must stay under before a timed phase (default: 5)
# DTG_GPU_PROBES            utilization samples per idle check (default: 10)
# DTG_GPU_PROBE_INTERVAL    seconds between those samples (default: 1)
# DTG_GPU_IDLE_ROUNDS       idle checks, GPU and CPU together, before giving up and noting it in warnings.txt (default: 60)
# DTG_GPU_IDLE_RETRY        seconds between idle checks when the GPU was busy (default: 30)
# DTG_EXCLUSIVE_CHECK       1 makes the run wait for a quiet CPU, log what else uses the GPU and the CPU, and
#                           refuse itself afterwards when it was not alone (dtguards exclusive); 0 turns that off
#                           (default: 1)
# DTG_CPU_IDLE_MAX_LOAD     1-minute load average the CPU must be under before the idle window and each timed
#                           phase (default: 2); the run is refused above DTG_CPU_MAX_LOAD (default: 4, read by
#                           dtguards exclusive), a looser limit because the load also moves while we measure
# DTG_CPU_IDLE_RETRY        seconds between idle checks when the CPU was busy (default: 15)
# DTG_LOADAVG_FILE          where the load average is read from (default: /proc/loadavg)
# DTG_LOAD_SAMPLE_SECONDS   seconds between the load samples written to load.txt (default: 5)
# DTG_MONITOR_TAIL_SECONDS  seconds the logs keep running after the last phase, so they cover its end (default: 2)
#
# A machine without nvidia-smi still runs: GPU sampling and the idle check are skipped and the run says so in
# warnings.txt, so only the energy and memory columns are missing. The exclusive-use checks (CPU wait, process and
# load logs, refusal) are skipped the same way, and when the server is not on the GPU (DTG_DOCKER_GPUS empty or
# DTG_GPU_LAYERS 0): there the server itself is the load.

DTG_REPO_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
if [ -n "${DTG_PYTHON:-}" ]; then DTG=${DTG:-"$DTG_PYTHON -m dtguards"}; else DTG=${DTG:-dtguards}; fi
DTG_NVIDIA_SMI=${DTG_NVIDIA_SMI:-nvidia-smi}
DTG_WORK_DIR=${DTG_WORK_DIR:-$PWD/runs}
mkdir -p "$DTG_WORK_DIR" && DTG_WORK_DIR=$(cd "$DTG_WORK_DIR" && pwd)  # absolute: it is bind-mounted into containers
DTG_CONFIG_DIR=${DTG_CONFIG_DIR:-$DTG_REPO_DIR/configs}
DTG_SERVER_PORT=${DTG_SERVER_PORT:-8097}
DTG_SERVER_WAIT_TICKS=${DTG_SERVER_WAIT_TICKS:-900}
DTG_SERVER_WAIT_INTERVAL=${DTG_SERVER_WAIT_INTERVAL:-0.5}
DTG_IDLE_SECONDS=${DTG_IDLE_SECONDS:-20}
DTG_GPU_SAMPLE_MS=${DTG_GPU_SAMPLE_MS:-200}
DTG_GPU_IDLE_MAX_UTIL=${DTG_GPU_IDLE_MAX_UTIL:-5}
DTG_GPU_PROBES=${DTG_GPU_PROBES:-10}
DTG_GPU_PROBE_INTERVAL=${DTG_GPU_PROBE_INTERVAL:-1}
DTG_GPU_IDLE_ROUNDS=${DTG_GPU_IDLE_ROUNDS:-60}
DTG_GPU_IDLE_RETRY=${DTG_GPU_IDLE_RETRY:-30}
DTG_EXCLUSIVE_CHECK=${DTG_EXCLUSIVE_CHECK:-1}
DTG_CPU_IDLE_MAX_LOAD=${DTG_CPU_IDLE_MAX_LOAD:-2}
DTG_CPU_IDLE_RETRY=${DTG_CPU_IDLE_RETRY:-15}
DTG_LOADAVG_FILE=${DTG_LOADAVG_FILE:-/proc/loadavg}
DTG_LOAD_SAMPLE_SECONDS=${DTG_LOAD_SAMPLE_SECONDS:-5}
DTG_MONITOR_TAIL_SECONDS=${DTG_MONITOR_TAIL_SECONDS:-2}
export DTG_WORK_DIR DTG_CONFIG_DIR

DATA_DIR=$DTG_WORK_DIR/data
PROMPTS_DIR=$DTG_WORK_DIR/prompts
PROMPTS_LATE_DIR=$DTG_WORK_DIR/prompts-late
GGUF_DIR=$DTG_WORK_DIR/gguf
RESULTS_DIR=$DTG_WORK_DIR/results

if command -v "$DTG_NVIDIA_SMI" >/dev/null 2>&1; then HAVE_GPU=1; else HAVE_GPU=0; fi
# EXCLUSIVE=1: this run watches the machine and is refused when it was not alone (see DTG_EXCLUSIVE_CHECK above)
EXCLUSIVE=0
if [ "$DTG_EXCLUSIVE_CHECK" = 1 ] && [ "$HAVE_GPU" = 1 ] && [ -n "${DTG_DOCKER_GPUS-all}" ] && [ "${DTG_GPU_LAYERS:-999}" != 0 ]; then
  EXCLUSIVE=1
fi

# mark NAME: append NAME and the wall-clock time to the phase table of the current run
mark() { echo "$1,$(date +%s.%N)" >> "$RUN_DIR/phases.csv"; }

# record_apps LABEL: the processes using the GPU at the start of a phase (another process invalidates the phase)
record_apps() {
  [ "$HAVE_GPU" = 1 ] || return 0
  echo "$1,$("$DTG_NVIDIA_SMI" --query-compute-apps=pid,process_name,used_memory --format=csv,noheader | tr '\n' ';')" >> "$RUN_DIR/apps.csv"
}

# describe_gpu: time zone and GPU facts of the run
describe_gpu() {
  date +%z > "$RUN_DIR/tz.txt"
  if [ "$HAVE_GPU" = 1 ]; then
    "$DTG_NVIDIA_SMI" --query-gpu=name,driver_version,memory.total,power.limit --format=csv,noheader > "$RUN_DIR/gpu_info.txt"
  else
    echo "$DTG_NVIDIA_SMI not found: GPU sampling skipped" >> "$RUN_DIR/warnings.txt"
  fi
  if [ "$EXCLUSIVE" = 0 ] && [ "$DTG_EXCLUSIVE_CHECK" = 1 ]; then
    echo "exclusive-use checks skipped: they need nvidia-smi and a server on the GPU" >> "$RUN_DIR/warnings.txt"
  fi
}

# start_gpu_sampler: sample memory, utilization and power into gpu.csv until stop_gpu_sampler
SAMPLER_PID=""
start_gpu_sampler() {
  [ "$HAVE_GPU" = 1 ] || return 0
  "$DTG_NVIDIA_SMI" --query-gpu=timestamp,memory.used,utilization.gpu,power.draw --format=csv,noheader,nounits \
    -lms "$DTG_GPU_SAMPLE_MS" >> "$RUN_DIR/gpu.csv" &
  SAMPLER_PID=$!
}
stop_gpu_sampler() {
  [ -n "$SAMPLER_PID" ] && kill "$SAMPLER_PID" 2>/dev/null
  SAMPLER_PID=""
  return 0
}

# sample_load: one line of load.txt, "<epoch> <1-minute load> <pid> <%cpu> <command>" of the busiest process, so a
# refusal can name who loaded the machine
sample_load() {
  local load
  read -r load _ < "$DTG_LOADAVG_FILE" || return 0
  echo "$(date +%s) $load $(top -bn1 -o %CPU 2>/dev/null | sed -n 8p | awk '{print $1, $9, $12}')"
}

# start_monitors: until stop_monitors, log everything else that uses the machine, for dtguards exclusive: nvidia-smi
# pmon (one line per second and process on the GPU, which the idle check by utilization alone does not keep) into
# pmon.txt, and the load average (every DTG_LOAD_SAMPLE_SECONDS) into load.txt. The load is logged because a model
# server of another user can fill the processor while the GPU stays nearly idle, which pmon does not show.
PMON_PID=""
LOAD_PID=""
start_monitors() {
  [ "$EXCLUSIVE" = 1 ] || return 0
  "$DTG_NVIDIA_SMI" pmon -s u -d 1 -o DT >> "$RUN_DIR/pmon.txt" 2>&1 &
  PMON_PID=$!
  while :; do sample_load; sleep "$DTG_LOAD_SAMPLE_SECONDS"; done >> "$RUN_DIR/load.txt" 2>&1 &
  LOAD_PID=$!
  # with no process on the GPU, as before the idle window of a clean machine, pmon may print nothing: the check takes
  # this mark as the start of the log
  mark monitors_start
}
stop_monitors() {
  [ -n "$PMON_PID$LOAD_PID" ] || return 0
  sleep "$DTG_MONITOR_TAIL_SECONDS"
  sample_load >> "$RUN_DIR/load.txt"
  kill "$PMON_PID" "$LOAD_PID" 2>/dev/null
  PMON_PID=""
  LOAD_PID=""
  return 0
}

# record_server_pid LABEL PID: the host pid of a server we started, which dtguards exclusive needs to tell our server
# from the other processes on the GPU
record_server_pid() {
  [ "$EXCLUSIVE" = 1 ] || return 0
  echo "$1 $2" >> "$RUN_DIR/server_pids.txt"
}

# exclusive_check: refuse the run when it was not alone on the machine. dtguards exclusive reads the logs after the
# monitors stop, writes exclusive.txt and replaces OK with FAILED when another process used the GPU during the idle
# window or a timed phase, the GPU log never saw our server, or the CPU load went above DTG_CPU_MAX_LOAD. Returns 1
# when the run is refused.
exclusive_check() {
  [ "$EXCLUSIVE" = 1 ] || return 0
  # shellcheck disable=SC2086
  $DTG exclusive "$RUN_DIR" > /dev/null
}

# cpu_idle: whether the 1-minute load average is under DTG_CPU_IDLE_MAX_LOAD (always, when the checks are off)
cpu_idle() {
  [ "$EXCLUSIVE" = 1 ] || return 0
  local load
  read -r load _ < "$DTG_LOADAVG_FILE" || return 0
  awk -v current="$load" -v max="$DTG_CPU_IDLE_MAX_LOAD" 'BEGIN { exit !(current + 0 < max) }'
}

# wait_idle: before the idle window (the baseline of memory and energy) and before each timed phase, with our
# server stopped or idle, the GPU must stay under DTG_GPU_IDLE_MAX_UTIL percent for DTG_GPU_PROBES seconds (a process
# that only holds memory does not count) and the CPU load average under DTG_CPU_IDLE_MAX_LOAD. Right after a
# conversion the load still carries it, and the latency is measured at the client, so a busy CPU would move it.
# After DTG_GPU_IDLE_ROUNDS checks it carries on and notes the other processes in warnings.txt, so the phase is
# marked suspect in the analysis; dtguards exclusive then refuses the run if the load or a process on the GPU got in.
wait_idle() {
  [ "$HAVE_GPU" = 1 ] || return 0
  local round probe peak
  for round in $(seq 1 "$DTG_GPU_IDLE_ROUNDS"); do
    if cpu_idle; then
      peak=$(for probe in $(seq 1 "$DTG_GPU_PROBES"); do
        "$DTG_NVIDIA_SMI" --query-gpu=utilization.gpu --format=csv,noheader,nounits
        sleep "$DTG_GPU_PROBE_INTERVAL"
      done | sort -n | tail -1)
      [ "${peak:-0}" -le "$DTG_GPU_IDLE_MAX_UTIL" ] && return 0
      sleep "$DTG_GPU_IDLE_RETRY"
    else
      sleep "$DTG_CPU_IDLE_RETRY"
    fi
  done
  echo "GPU or CPU in use by another process after $DTG_GPU_IDLE_ROUNDS checks: $("$DTG_NVIDIA_SMI" --query-compute-apps=pid,process_name --format=csv,noheader | tr '\n' ';') load $(cut -d' ' -f1 "$DTG_LOADAVG_FILE" 2>/dev/null)" >> "$RUN_DIR/warnings.txt"
}

# wait_for_server URL TICKS INTERVAL ALIVE_COMMAND...: 0 once /health answers ok; 1 if the server died or timed out
wait_for_server() {
  local url=$1 ticks=$2 interval=$3 i health
  shift 3
  for i in $(seq 1 "$ticks"); do
    health=$(curl -s -m 3 "$url/health" || true)
    case $health in *'"ok"'*) return 0 ;; esac
    "$@" || return 1
    sleep "$interval"
  done
  return 1
}

# container_running NAME
container_running() { [ -n "$(docker ps -q -f "name=^$1\$")" ]; }

# container_pid NAME: the host pid of the main process of a container, the one nvidia-smi pmon shows
container_pid() { docker inspect -f '{{.State.Pid}}' "$1" 2>/dev/null; }

# server_args CONTEXT PARALLEL [EXTRA llama-server ARGS...]: the llama-server arguments every launch shares, in the
# array SERVER_ARGS: all layers on the GPU (DTG_GPU_LAYERS), --check-tensors (the server checks every tensor for
# invalid values while loading, so a damaged file fails to load instead of being measured), and the context for
# all slots (CONTEXT per request times PARALLEL). The model and the address are added by the caller.
server_args() {
  local context=$1 parallel=$2
  shift 2
  SERVER_ARGS=(-ngl "${DTG_GPU_LAYERS:-999}" --check-tensors -c $((context * parallel)) --parallel "$parallel" "$@")
}

# docker_server NAME IMAGE GGUF CONTEXT PARALLEL [EXTRA llama-server ARGS...]: start llama-server in a container
# that sees the GPU(s) named by DTG_DOCKER_GPUS (default: all; empty for CPU only) and the model read-only.
docker_server() {
  local name=$1 image=$2 gguf=$3 context=$4 parallel=$5
  shift 5
  local gpu_args=()
  [ -n "${DTG_DOCKER_GPUS-all}" ] && gpu_args=(--gpus "${DTG_DOCKER_GPUS-all}")
  server_args "$context" "$parallel" "$@"
  docker rm -f "$name" >/dev/null 2>&1
  docker run -d --name "$name" "${gpu_args[@]}" -p "127.0.0.1:$DTG_SERVER_PORT:8080" \
    -v "$(dirname "$gguf"):/g:ro" "$image" -m "/g/$(basename "$gguf")" "${SERVER_ARGS[@]}" \
    --host 0.0.0.0 --port 8080 >/dev/null
}

# queue_rows FILE: the non-comment, non-blank lines of a queue list
queue_rows() { grep -v '^[[:space:]]*\(#\|$\)' "$1"; }

# json_number FILE KEY: the integer value of KEY in a flat JSON file, empty when absent
json_number() { grep -o "\"$2\": *[0-9]*" "$1" | grep -o '[0-9]*$' || true; }

# has_stage STAGE: whether STAGE is in the comma-separated list in STAGES
has_stage() { [[ ,$STAGES, == *,$1,* ]]; }
