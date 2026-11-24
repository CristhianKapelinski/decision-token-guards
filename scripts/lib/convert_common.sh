#!/bin/bash
# Downloading and converting the weights of a guard, shared by run_guard_queue.sh and run_timing_repetitions.sh;
# sourced after lib/common.sh, never executed. The settings (DTG_CONVERT_IMAGE, DTG_CONVERT_PYTHON,
# DTG_CONVERT_SCRIPT, DTG_QUANTIZE_BIN, DTG_HF_ENV_FILE) are described in run_guard_queue.sh.

CONVERT_IMAGE=${DTG_CONVERT_IMAGE:-ghcr.io/ggml-org/llama.cpp:full-cuda}
HF_ENV_FILE=${DTG_HF_ENV_FILE:-$DTG_WORK_DIR/.hf_env}
env_args=()
[ -f "$HF_ENV_FILE" ] && env_args=(--env-file "$HF_ENV_FILE")

# convert_guard NAME REPO REVISION QUANTS DROP_BF16_FLAG OUT_DIR: download the weights and write the GGUF files into
# OUT_DIR (under DTG_WORK_DIR, which the container sees as /work), in the conversion image or, when DTG_CONVERT_PYTHON
# is set, on this machine with the tools that DTG_CONVERT_PYTHON, DTG_CONVERT_SCRIPT, DTG_QUANTIZE_BIN and
# DTG_GGUF_PY name. The token of the env file reaches the command through its environment only.
convert_guard() {
  local name=$1 repo=$2 revision=$3 quants=$4 drop_bf16=$5 out_dir=$6 token
  if [ -n "${DTG_CONVERT_PYTHON:-}" ]; then
    token=$(sed -n 's/^HF_TOKEN=//p' "$HF_ENV_FILE" 2>/dev/null | head -n 1)
    # shellcheck disable=SC2086
    HF_TOKEN=${token:-${HF_TOKEN:-}} $DTG convert "$name" "$repo" "$revision" "$out_dir" --quants "$quants" $drop_bf16
  else
    # shellcheck disable=SC2086
    docker run --rm --name "convert-$name" --user "$(id -u):$(id -g)" -e HOME=/tmp -e USER="$(id -un)" -e LOGNAME="$(id -un)" \
      "${env_args[@]}" -e PYTHONPATH=/repo/src -e PYTHONDONTWRITEBYTECODE=1 \
      -v "$DTG_REPO_DIR:/repo:ro" -v "$DTG_WORK_DIR:/work" --entrypoint python3 "$CONVERT_IMAGE" \
      -m dtguards convert "$name" "$repo" "$revision" "/work/${out_dir#"$DTG_WORK_DIR"/}" --quants "$quants" $drop_bf16
  fi
}

# convert_precisions NAME REPO REVISION PRECISIONS OUT_DIR: convert_guard for the precisions of a queue line. Only the
# quantized types are produced; BF16 is the converted file itself, and a line with only BF16 (a GPU that measures the
# 16-bit weights alone) converts without quantizing ("-").
convert_precisions() {
  local quants drop_bf16=--drop-bf16
  quants=$(printf '%s\n' ${4//,/ } | grep -vx BF16 | paste -sd, -)
  [[ ,$4, == *,BF16,* ]] && drop_bf16=""
  convert_guard "$1" "$2" "$3" "${quants:--}" "$drop_bf16" "$5"
}
