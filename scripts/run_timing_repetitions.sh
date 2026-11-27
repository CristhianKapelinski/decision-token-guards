#!/bin/bash
# Repeat the timed phases of a queue of models, REPS times for each precision: rebuild the weights, check that they are
# the weights of the original measurement, run repeat_timing.sh in a folder of its own for every repetition and measure
# again a repetition that was refused.
#
# Usage: scripts/run_timing_repetitions.sh KIND REPS [QUEUE]
#   KIND   guard     QUEUE lines as in run_guard_queue.sh: name, Hub repository, revision, precisions
#                    (default: configs/guards.tsv)
#          decision  QUEUE lines as in run_decision_queue.sh: name, GGUF repository, revision, precisions, file-name
#                    prefix (default: configs/decision_local.tsv)
#   REPS   repetitions of each precision
#
# For each model:
#   1. The weights are fetched again into gguf-repeat/<name>/: a guard is downloaded and converted as
#      run_guard_queue.sh does, a decision model is the official GGUF file. A repository of - uses the files of
#      gguf/ (the queue folder), which are never deleted.
#   2. The SHA-256 of every file is compared with the original measurement, the conversion record gguf/<name>.json of
#      a guard or results/<name>/<precision>/sha256.txt of a decision model. A different digest, or no original to
#      compare with, ends the model without measuring: the repetitions would not be of the weights that were measured.
#   3. The repetitions run alternating the precisions (Q8_0 r1, Q4_K_M r1, Q8_0 r2, ...), each by repeat_timing.sh in
#      repetitions/<name>/<precision>/r<NN>/ with a new server. Each repetition gets the SHA-256 of the original
#      measurement (DTG_EXPECTED_SHA256) and checks the weights again, with the page cache dropped, before measuring
#      and after the phases. A repetition without OK (refused because another process used the machine, a server that
#      did not come up, weights that read differently) is moved to repetitions-refused/ and measured again in a new
#      folder, up to DTG_REPEAT_ATTEMPTS times (default 4) with DTG_REPEAT_RETRY_SECONDS between them (default 60).
#   4. The files fetched are deleted, unless DTG_KEEP_GGUF=1.
# A model is done when every repetition has OK, so the queue can be started again after an interruption. Each model
# ends with a line: REPETITIONS-DONE <name> <precision>=<done>/<REPS> ..., REPETITIONS-INCOMPLETE <name> ... when a
# repetition stayed refused, or SHA256-DIFFERENT <name> <precision>: ... Settings as in the other queue scripts
# (DTG_WORK_DIR, DTG_LLAMA_SERVER, DTG_CONVERT_PYTHON, DTG_HF_ENV_FILE, ...).
set -u
usage() { echo "usage: $0 guard|decision REPS [QUEUE]" >&2; exit 2; }
[ $# -ge 2 ] || usage
KIND=$1 REPS=$2
# shellcheck source=lib/common.sh
. "$(dirname "${BASH_SOURCE[0]}")/lib/common.sh"
# shellcheck source=lib/convert_common.sh
. "$(dirname "${BASH_SOURCE[0]}")/lib/convert_common.sh"
case $KIND in
  guard) QUEUE=${3:-$DTG_CONFIG_DIR/guards.tsv} ;;
  decision) QUEUE=${3:-$DTG_CONFIG_DIR/decision_local.tsv} ;;
  *) usage ;;
esac
[[ $REPS =~ ^[1-9][0-9]*$ ]] || usage
[ -f "$QUEUE" ] || { echo "queue not found: $QUEUE" >&2; exit 2; }
REPEAT=$(dirname "${BASH_SOURCE[0]}")/repeat_timing.sh
REPEAT_DIR=$DTG_WORK_DIR/repetitions
REFUSED_DIR=$DTG_WORK_DIR/repetitions-refused
FETCH_DIR=$DTG_WORK_DIR/gguf-repeat
ATTEMPTS=${DTG_REPEAT_ATTEMPTS:-4}
RETRY_SECONDS=${DTG_REPEAT_RETRY_SECONDS:-60}
mkdir -p "$REPEAT_DIR" "$REFUSED_DIR" "$FETCH_DIR"
trap '[ "${DTG_REMOVE_HF_ENV_FILE:-0}" = 1 ] && rm -f "$HF_ENV_FILE"' EXIT

# repetition_dir NAME PRECISION N
repetition_dir() { echo "$REPEAT_DIR/$1/$2/r$(printf '%02d' "$3")"; }

# tally NAME PRECISIONS: sets TALLY to "<precision>=<done>/<REPS> ..." and returns 0 when every repetition is done
TALLY=""
tally() {
  local quant done_count r pending=0
  TALLY=""
  for quant in ${2//,/ }; do
    done_count=0
    for r in $(seq 1 "$REPS"); do
      [ -f "$(repetition_dir "$1" "$quant" "$r")/OK" ] && done_count=$((done_count + 1))
    done
    TALLY="$TALLY${TALLY:+ }$quant=$done_count/$REPS"
    [ "$done_count" = "$REPS" ] || pending=1
  done
  return $pending
}

# fetch_weights NAME REPO REVISION PRECISIONS PREFIX FOLDER: produce the GGUF files in FOLDER
fetch_weights() {
  local quant
  mkdir -p "$6"
  if [ "$KIND" = guard ]; then
    convert_precisions "$1" "$2" "$3" "$4" "$6" > "$6/convert.log" 2>&1 < /dev/null \
      || { echo "FAILED conversion $1: $(tail -n 1 "$6/convert.log" | head -c 300)"; return 1; }
  else
    for quant in ${4//,/ }; do
      $DTG download "$2" "$3" "$6" "$5$quant.gguf" > "$6/download-$quant.log" 2>&1 \
        || { echo "FAILED download $1 $quant"; return 1; }
    done
  fi
}

# drop_weights FOLDER: delete the GGUF files fetched into FOLDER, unless DTG_KEEP_GGUF=1
drop_weights() {
  [ "${DTG_KEEP_GGUF:-0}" = 1 ] || find "$1" -maxdepth 1 -name '*.gguf' -delete
}

# weights_file NAME PRECISION PREFIX FOLDER
weights_file() {
  if [ "$KIND" = decision ]; then echo "$4/$3$2.gguf"; else echo "$4/$1-$2.gguf"; fi
}

# original_sha256 NAME PRECISION: SHA-256 of the weights of the original measurement, empty when it was not recorded
original_sha256() {
  if [ "$KIND" = decision ]; then
    awk 'NR == 1 {print $1}' "$RESULTS_DIR/$1/$2/sha256.txt" 2>/dev/null
  else
    awk -v quant="\"$2\":" '$1 == quant {inside = 1} inside && $1 == "\"sha256\":" {gsub(/[",]/, "", $2); print $2; exit}' \
      "$GGUF_DIR/$1.json" 2>/dev/null
  fi
}

# check_weights NAME PRECISIONS PREFIX FOLDER: 1 at the first file whose SHA-256 is not that of the original measurement.
# The page cache of each file is dropped before it is read: a fault in a memory module can flip bits of the cached copy
# of a file that is right on the disk, and that would end the model on a digest that is not the file's.
check_weights() {
  local quant original now file
  for quant in ${2//,/ }; do
    original=$(original_sha256 "$1" "$quant")
    file=$(weights_file "$1" "$quant" "$3" "$4")
    dd if="$file" iflag=nocache count=0 status=none 2> /dev/null
    now=$(sha256sum "$file" 2>/dev/null | cut -d' ' -f1)
    if [ -z "$original" ] || [ "$original" != "$now" ]; then
      echo "SHA256-DIFFERENT $1 $quant: original ${original:-unknown}, now ${now:-no file}"
      return 1
    fi
    echo "sha256 equal to the original: $1 $quant ${now:0:12}"
  done
}

# repeat_all NAME PRECISIONS PREFIX FOLDER: every repetition of every precision, alternating the precisions
repeat_all() {
  local r quant folder attempt
  for r in $(seq 1 "$REPS"); do
    for quant in ${2//,/ }; do
      folder=$(repetition_dir "$1" "$quant" "$r")
      for attempt in $(seq 1 "$ATTEMPTS"); do
        [ -f "$folder/OK" ] && break
        [ -d "$folder" ] && mv "$folder" "$REFUSED_DIR/$1-$quant-r$r-$(date +%s%N)"
        echo "repetition $r of $REPS: $1 $quant, attempt $attempt"
        DTG_REPETITION=$r DTG_EXPECTED_SHA256=$(original_sha256 "$1" "$quant") \
          bash "$REPEAT" "$KIND" "$1" "$quant" "$(weights_file "$1" "$quant" "$3" "$4")" \
          > "$REPEAT_DIR/log-$1-$quant-r$r.log" 2>&1 < /dev/null
        [ -f "$folder/OK" ] && break
        echo "  refused: $(head -c 300 "$folder/FAILED" 2>/dev/null)"
        [ "$attempt" -lt "$ATTEMPTS" ] && sleep "$RETRY_SECONDS"
      done
    done
  done
}

total=$(queue_rows "$QUEUE" | grep -c .)
count=0
while read -r name repo revision precisions prefix <&3; do
  count=$((count + 1))
  echo "model $count/$total: $name ($precisions), $REPS repetitions"
  if tally "$name" "$precisions"; then echo "already measured: $name"; continue; fi
  fetched=0
  folder=$GGUF_DIR
  [ "$KIND" = decision ] && folder=$GGUF_DIR/$name
  if [ "$repo" != "-" ]; then
    fetched=1
    folder=$FETCH_DIR/$name
    fetch_weights "$name" "$repo" "$revision" "$precisions" "$prefix" "$folder" || { drop_weights "$folder"; continue; }
  fi
  if check_weights "$name" "$precisions" "$prefix" "$folder"; then
    repeat_all "$name" "$precisions" "$prefix" "$folder"
    if tally "$name" "$precisions"; then echo "REPETITIONS-DONE $name $TALLY"; else echo "REPETITIONS-INCOMPLETE $name $TALLY"; fi
  fi
  [ "$fetched" = 1 ] && drop_weights "$folder"
done 3< <(queue_rows "$QUEUE")
echo "QUEUE-DONE"
