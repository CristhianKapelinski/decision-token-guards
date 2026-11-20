#!/bin/bash
# Run a queue of guards on one machine, one model at a time: download the official weights and convert them to
# GGUF (in the llama.cpp conversion image), measure each precision with measure_guard.sh and delete the GGUF
# files. The JSON next to them keeps the SHA-256 of every file. Nothing else should use the GPU meanwhile.
# On a machine without containers set DTG_CONVERT_PYTHON (conversion on the machine) and DTG_LLAMA_SERVER (the
# measurements use measure_guard_native.sh), see below.
#
# Usage: scripts/run_guard_queue.sh [QUEUE]        (default: configs/guards.tsv)
#
# QUEUE lines: name, Hub repository, pinned revision, precisions (comma separated: Q8_0,Q4_K_M,BF16). Only the
# quantized types of the line are produced, so a line with BF16 alone converts without quantizing. A
# repository of - uses the GGUF files already in gguf/. The prompts of every guard must exist in
# DTG_WORK_DIR/prompts (see `dtguards prompts build`). Stages per precision: Q8_0 runs accuracy, full_output,
# cost and throughput; the other precisions run accuracy and cost.
#
# A precision is done when results/<guard>/<precision>/OK exists (and late/OK when the guard has late prompts);
# done precisions are skipped, so the queue can be started again after an interruption.
#   DTG_SERVER_IMAGE        llama.cpp server image (see measure_guard.sh)
#   DTG_LLAMA_SERVER        llama-server binary; when set, the measurements start it directly instead of a
#                           container (see measure_guard_native.sh)
#   DTG_CONVERT_IMAGE       llama.cpp image with convert_hf_to_gguf.py and llama-quantize
#                           (default: ghcr.io/ggml-org/llama.cpp:full-cuda)
#   DTG_CONVERT_PYTHON      interpreter command that runs convert_hf_to_gguf.py; when set, the conversion runs
#                           on this machine with $DTG convert (which then needs numpy and gguf-py, see
#                           DTG_GGUF_PY) and no container. It can be a wrapper script that starts the Python of
#                           the conversion image through the image's own dynamic loader. DTG_CONVERT_SCRIPT and
#                           DTG_QUANTIZE_BIN (also a wrapper if need be) name the other two tools.
#   DTG_HF_ENV_FILE         Docker env file with HF_TOKEN for gated repositories (default: DTG_WORK_DIR/.hf_env,
#                           used when it exists); DTG_REMOVE_HF_ENV_FILE=1 deletes it when the queue ends
#   DTG_DEFAULT_PARALLEL    requests in parallel when a guard config has no "parallel" (default: 6)
#   DTG_DEFAULT_CONTEXT     context per request when a guard config has no "context" (default: 6144)
#   DTG_THROUGHPUT_CONTEXT  context per request in the throughput stage (8 requests in parallel) when a guard
#                           config has no "throughput_context" (default: 4096)
#   DTG_FULL_OUTPUT_SAMPLE  items per dataset in the full-output sample (default: 300)
#   DTG_KEEP_GGUF           1 keeps the GGUF files after the measurement (default: 0)
set -u
# shellcheck source=lib/common.sh
. "$(dirname "${BASH_SOURCE[0]}")/lib/common.sh"
QUEUE=${1:-$DTG_CONFIG_DIR/guards.tsv}
CONVERT_IMAGE=${DTG_CONVERT_IMAGE:-ghcr.io/ggml-org/llama.cpp:full-cuda}
HF_ENV_FILE=${DTG_HF_ENV_FILE:-$DTG_WORK_DIR/.hf_env}
SCRIPTS=$(dirname "${BASH_SOURCE[0]}")
# the server runs in a container (measure_guard.sh), or as the llama-server binary DTG_LLAMA_SERVER names when it is
# set (measure_guard_native.sh); the stages, phases and files are the same either way
MEASURE=$SCRIPTS/measure_guard.sh
[ -n "${DTG_LLAMA_SERVER:-}" ] && MEASURE=$SCRIPTS/measure_guard_native.sh
[ -f "$QUEUE" ] || { echo "queue not found: $QUEUE" >&2; exit 2; }
trap '[ "${DTG_REMOVE_HF_ENV_FILE:-0}" = 1 ] && rm -f "$HF_ENV_FILE"' EXIT
mkdir -p "$RESULTS_DIR" "$GGUF_DIR"

# the full-output read runs on a fixed sample (the smallest SHA-1 of the item id, per dataset); rewriting it is
# idempotent and leaves reasoning guards, whose sample comes with the prompt builder, alone
$DTG sample full-output "$PROMPTS_DIR" "${DTG_FULL_OUTPUT_SAMPLE:-300}" || echo "WARNING: full-output sample not rewritten"

precision_done() {
  [ -f "$RESULTS_DIR/$1/$2/OK" ] && { [ ! -f "$PROMPTS_LATE_DIR/$1.jsonl" ] || [ -f "$RESULTS_DIR/$1/$2/late/OK" ]; }
}

env_args=()
[ -f "$HF_ENV_FILE" ] && env_args=(--env-file "$HF_ENV_FILE")

# convert_guard NAME REPO REVISION QUANTS DROP_BF16_FLAG: download the weights and write the GGUF files into
# GGUF_DIR, in the conversion image or, when DTG_CONVERT_PYTHON is set, on this machine with the tools that
# DTG_CONVERT_PYTHON, DTG_CONVERT_SCRIPT, DTG_QUANTIZE_BIN and DTG_GGUF_PY name. The token of the env file reaches
# the command through its environment only.
convert_guard() {
  local name=$1 repo=$2 revision=$3 quants=$4 drop_bf16=$5 token
  if [ -n "${DTG_CONVERT_PYTHON:-}" ]; then
    token=$(sed -n 's/^HF_TOKEN=//p' "$HF_ENV_FILE" 2>/dev/null | head -n 1)
    # shellcheck disable=SC2086
    HF_TOKEN=${token:-${HF_TOKEN:-}} $DTG convert "$name" "$repo" "$revision" "$GGUF_DIR" --quants "$quants" $drop_bf16
  else
    # shellcheck disable=SC2086
    docker run --rm --name "convert-$name" --user "$(id -u):$(id -g)" -e HOME=/tmp -e USER="$(id -un)" -e LOGNAME="$(id -un)" \
      "${env_args[@]}" -e PYTHONPATH=/repo/src -e PYTHONDONTWRITEBYTECODE=1 \
      -v "$DTG_REPO_DIR:/repo:ro" -v "$DTG_WORK_DIR:/work" --entrypoint python3 "$CONVERT_IMAGE" \
      -m dtguards convert "$name" "$repo" "$revision" /work/gguf --quants "$quants" $drop_bf16
  fi
}
total=$(queue_rows "$QUEUE" | grep -c .)
count=0
while read -r name repo revision precisions <&3; do
  count=$((count + 1))
  echo "model $count/$total: $name ($precisions)"
  missing_file=0
  pending=0
  for quant in ${precisions//,/ }; do
    precision_done "$name" "$quant" && continue
    pending=1
    [ -f "$GGUF_DIR/$name-$quant.gguf" ] || missing_file=1
  done
  if [ "$pending" = 0 ]; then
    echo "already measured: $name"
    mkdir -p "$RESULTS_DIR/$name" && touch "$RESULTS_DIR/$name/DONE"
    continue
  fi
  if [ "$repo" != "-" ] && [ "$missing_file" = 1 ]; then
    # the quantized types of the line; BF16 is the converted file itself, and a line with only BF16 (a GPU that
    # measures the 16-bit weights alone) converts without quantizing ("-")
    quants=$(printf '%s\n' ${precisions//,/ } | grep -vx BF16 | paste -sd, -)
    drop_bf16=--drop-bf16
    [[ ,$precisions, == *,BF16,* ]] && drop_bf16=""
    convert_guard "$name" "$repo" "$revision" "${quants:--}" "$drop_bf16" > "$GGUF_DIR/convert-$name.log" 2>&1 < /dev/null \
      || { echo "FAILED conversion $name: $(tail -n 1 "$GGUF_DIR/convert-$name.log" | head -c 300)"; continue; }
  fi
  all_done=1
  for quant in ${precisions//,/ }; do
    precision_done "$name" "$quant" && continue
    gguf=$GGUF_DIR/$name-$quant.gguf
    [ -f "$gguf" ] || { echo "MISSING $gguf"; all_done=0; continue; }
    stages=accuracy,cost
    [ "$quant" = Q8_0 ] && stages=accuracy,full_output,cost,throughput
    # requests in parallel and context per request (in the throughput stage too): from the guard config, else
    # the defaults
    parallel=$(json_number "$DTG_CONFIG_DIR/guards/$name.json" parallel)
    context=$(json_number "$DTG_CONFIG_DIR/guards/$name.json" context)
    throughput_context=$(json_number "$DTG_CONFIG_DIR/guards/$name.json" throughput_context)
    parallel=${parallel:-${DTG_DEFAULT_PARALLEL:-6}}
    context=${context:-${DTG_DEFAULT_CONTEXT:-6144}}
    throughput_context=${throughput_context:-${DTG_THROUGHPUT_CONTEXT:-4096}}
    echo "measuring $name $quant ($stages, $parallel in parallel, context $context)"
    DTG_STAGES=$stages DTG_PARALLEL=$parallel DTG_CONTEXT=$context DTG_THROUGHPUT_CONTEXT=$throughput_context \
      bash "$MEASURE" "$name" "$quant" "$gguf" \
      > "$RESULTS_DIR/log-$name-$quant.log" 2>&1 < /dev/null \
      || echo "FAILED measurement $name $quant: $(head -c 300 "$RESULTS_DIR/$name/$quant/FAILED" 2>/dev/null)"
    precision_done "$name" "$quant" || all_done=0
  done
  [ "$all_done" = 1 ] && touch "$RESULTS_DIR/$name/DONE"
  if [ "$repo" != "-" ] && [ "${DTG_KEEP_GGUF:-0}" != 1 ]; then
    find "$GGUF_DIR" -maxdepth 1 -name "$name-*.gguf" -delete
  fi
done 3< <(queue_rows "$QUEUE")
echo "QUEUE-DONE"
