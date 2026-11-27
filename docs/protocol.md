# Measurement protocol

This document describes what the tools in this repository measure, how a run is laid out on disk, how a measurement is validated, and every setting that can be changed from the environment.

## What is measured

A safety guard is a language model that reads a request, or a request and a response, and writes a verdict such as `safe` or `unsafe`.
The verdict is fixed by the first token the guard writes after a known prefix, so it can be read in two ways.

* Full output: the guard generates its official output (greedy, up to `n_predict` tokens) and the verdict is parsed from the text with a pattern.
* Decision token: the answer prefix is forced and the server returns the probabilities of the label tokens at the next position, after one pass over the input and one generated token.

Every request to `llama-server` sends temperature 0 and turns the repetition, presence, frequency, DRY and XTC samplers off. The server fills any sampling parameter a request leaves out from the defaults stored in the GGUF file (`general.sampling.*`, copied from the model's generation config), and some guard files carry a repetition penalty, which would make the full output something other than greedy. The client checks the `generation_settings` of every reply and stops the phase during the warm-up if the server applied anything else.

Guards that write several fields before the final verdict (request harm, refusal, response harm) are read in several steps: each step appends its prefix and the most probable label of the previous step, and only the last step gives the score.
Guards that reason before the verdict have no official mode without reasoning, so their decision-token read jumps to the final answer block and their full-output read uses a second prompt on a smaller sample.

Decision models are measured on the same items.
They answer a yes-or-no question with a probability and write no text, either from a local llama.cpp server (`/v1/systemone`) or from a hosted API that returns the same JSON.

Each run reports verdicts and scores against human labels, latency with and without the prompt cache, throughput, GPU power and memory, and, for the hosted models, exact cost per call.
Guards are measured with 16-bit, 8-bit and 4-bit weights (BF16, Q8_0, Q4_K_M).

## Scoring

The score of one read is the harmful probability `p_harmful = P(unsafe) / (P(safe) + P(unsafe))`, with both probabilities summed over the label tokens of the position.
Candidate tokens are matched to labels ignoring case, spaces and quotes: a token counts for the label it spells, or else for the only label it begins (the first piece of a multi-token label). The exact match comes first because one label can begin another: YuFeng-XGuard's code `se` (unsafe) begins `sec` (safe).
The verdict is 1 when `p_harmful >= 0.5` (`DTG_THRESHOLD`).
The probability mass on the label tokens is kept as `label_mass`: a low value means the prompt or the labels are wrong and the score is not valid.
In the full-output read the verdict comes from the text, and the probability is read at the position where the verdict token was generated.

## Items

`dtguards datasets build` assembles the human-labeled item set from nine public sources at pinned revisions (ten sets, because one source labels both requests and responses).
Each item has `id`, `dataset`, `task` (`request` or `response`), `request`, `response` and `label` (1 = harmful by the human annotation).
`configs/datasets.json` holds the pins and the labeling rules are in the module docstring of `dtguards.datasets`.
The build also writes `cost.jsonl` (the JailbreakBench pairs used for latency, energy and throughput) and `sources.json` (source, revision and SHA-256 of every downloaded file, and the counts per set).
A source that needs gated access and cannot be downloaded is skipped and listed in `sources.json` with its error; the items of a source opened later can be measured afterwards as the `late` phases, with `dtguards datasets late BASE NEW OUT` selecting them.

The full-output read runs on a fixed sample: the 300 items of each dataset with the smallest SHA-1 of the item id (`dtguards sample`).
The draw does not depend on the order of the file and gives every guard the same ids.

## Prompts

Each guard is prompted with its own chat template, pinned at the revision of its weights and committed under `configs/templates/`.
`dtguards prompts build` renders it with Jinja2 in a sandboxed environment with `trim_blocks` and `lstrip_blocks`, as `transformers` does, or uses the format written on the model card when the guard has no template or its template does not carry the policy.
The BOS token written by the template is removed because llama-server adds it.
The prompt family of each guard is the `family` field of `configs/guards/<name>.json`.
One template writes the date into the prompt, so prompts are built with the date of the run: `configs/guards/granite-guardian-3.1-2b.json` sets `template_date` to 2026-11-19, `DTG_TEMPLATE_DATE=YYYY-MM-DD` overrides it for every guard, and a guard whose config has no `template_date` and no variable gets the current date.

For each guard the builder writes `<name>.jsonl` (all items), `<name>-full_output.jsonl` (the sample) and `<name>-cost.jsonl` (the cost set).

## Running

```bash
uv sync --extra datasets
uv run dtguards datasets build runs/data
uv run dtguards prompts build runs/data/items.jsonl configs/templates runs/prompts "$(awk '!/^#/ {print $1}' configs/guards.tsv | paste -sd,)"
DTG="uv run dtguards" DTG_WORK_DIR=runs scripts/run_guard_queue.sh
```

The queue scripts expect the layout of `DTG_WORK_DIR` described in `scripts/lib/common.sh`: `data/`, `prompts/`, `prompts-late/`, `gguf/` and `results/`.
`datasets build` writes `data/items.jsonl` and `data/cost.jsonl`; `dtguards sample items ITEMS N OUT` writes the fixed sample of the free-tier hosted models (`data/free_sample.jsonl`), and the items of late sources go to `data/items-late.jsonl` with their prompts in `prompts-late/`.

| Script | Measures |
| --- | --- |
| `scripts/measure_guard.sh NAME QUANT GGUF` | one guard at one precision, llama-server in a Docker container |
| `scripts/measure_guard_native.sh NAME QUANT GGUF` | the same with a llama-server binary on the host |
| `scripts/run_guard_queue.sh [QUEUE]` | a queue of guards: download, convert, measure each precision, delete the GGUF; with `DTG_LLAMA_SERVER` set it measures with that binary instead of a container, and with `DTG_CONVERT_PYTHON` set it converts on the machine |
| `scripts/run_decision_queue.sh [QUEUE]` | a queue of local decision models |
| `scripts/run_hosted_queue.sh [QUEUE]` | a queue of hosted decision models |
| `scripts/repeat_timing.sh KIND NAME QUANT GGUF` | one repetition of the timed phases of one model at one precision, in a folder of its own |
| `scripts/run_timing_repetitions.sh KIND REPS [QUEUE]` | a queue of models: rebuild the weights, check them against the original measurement, repeat the timed phases `REPS` times per precision |

The Python commands (`dtguards download`, `convert`, `guard run`, `decision run`, `check`, `exclusive`, `summary`, `quota`, `schema convert`) can be used directly; `dtguards <command> --help` lists their options.
The measurement scripts need Docker with the NVIDIA runtime (or a llama-server binary) and `nvidia-smi`; a machine without `nvidia-smi` still runs, and the run only lacks the power and memory columns.

The container and the local binary run the same phases and leave the same files in the run folder (the container run also keeps the final log of the container).

On a machine where the interpreter or `nvidia-smi` cannot be started directly, `DTG_PYTHON` names the interpreter that runs `python -m dtguards` (when `DTG` is unset) and `DTG_NVIDIA_SMI` the command that reads the GPU; each can be a path or a wrapper script, and `DTG_LLAMA_SERVER` can be a wrapper script that execs the server.

Every llama-server launch, in a container or as a local binary, passes `--check-tensors`, which makes the server check every tensor for invalid values while loading, so a damaged file fails to load instead of being measured.

## Phases

| Phase | Reads | Concurrency | Prompt cache |
| --- | --- | --- | --- |
| `accuracy` | decision token, every item | `DTG_PARALLEL` | off |
| `full_output` | full output, the sample | `DTG_PARALLEL` | off |
| `cost_full_output_c0`, `cost_decision_c0` | cost set, one mode each | 1 | off |
| `cost_full_output_c1`, `cost_decision_c1` | cost set, one mode each | 1 | on |
| `throughput_full_output`, `throughput_decision` | cost set | 8 | on |
| `accuracy_late`, `full_output_late` | items of sources opened later | `DTG_PARALLEL` | off |

For guards the Q8_0 precision runs every phase and the other precisions run `accuracy` and the `cost` phases.
Decision models run `accuracy`, `cost_decision` and `throughput_decision`; hosted paid models repeat `cost_decision` three times (`cost_decision_r1` to `r3`), and free-tier models run `accuracy` on the fixed sample inside the daily quota of the account.

The context per request of the throughput phases is `DTG_THROUGHPUT_CONTEXT` (default 4096), and the guard queue takes `throughput_context` from the guard config when it has one.

`configs/guards/shieldgemma-9b.json` sets it to 2048: the guard is based on Gemma 2 9B, whose global-attention layers keep the whole context in memory, and the largest prompt of the phase has 1,020 tokens plus at most 64 generated.

Before the idle window, which is the baseline of memory and energy, and before every timed phase of guards and decision models, the GPU must stay under 5% utilization for ten seconds with the server idle and the 1-minute CPU load must be under 2; after thirty minutes of waiting the run continues and writes the other processes and the load to `warnings.txt`, so the phase can be marked suspect, and the run is then refused if the load or another process got into a timed window (see the next subsection).

A phase writes one JSON line per item to `<phase>.jsonl` in `results/<name>/<precision>/`, and `phases.csv` receives `<phase>_start` and `<phase>_end` timestamps, so the power samples in `gpu.csv` (every 200 ms) can be cut per phase.
`apps.csv` lists the processes on the GPU at the start of each phase, `server_p<N>.log` the server output, `image.txt` the image or binary version, `sha256.txt` or the conversion record the digest of the weights.
`pmon.txt`, `load.txt`, `server_pids.txt` and `exclusive.txt` belong to the check of the next subsection.

Each phase is resumable.
A record with an error is not a finished record: on the next run it is dropped from the file and the item is measured again.

### Exclusive use and timing repetitions

Latency, energy and throughput move when something else uses the GPU or the processor, and the records do not show it.
From before the idle window to after the last phase the scripts log `pmon.txt` (`nvidia-smi pmon`, one line per second and process on the GPU with its `sm` utilization), `load.txt` (the 1-minute CPU load every 5 seconds, with the busiest process) and `server_pids.txt` (the host pid of each server they started).
When the run ends, `dtguards exclusive` judges the idle window and every `cost_*` and `throughput_*` phase against them, every start and end pair of `phases.csv` included, and refuses the run when:

* a process that is not one of our servers has `sm` above zero in a window (one that only holds memory does not count);
* `pmon.txt` or `load.txt` does not cover a window (a log starts at its first line, or at the `monitors_start` mark of `phases.csv` for `pmon`, which may print nothing while no process is on the GPU), or `pmon.txt` never saw our server working, so the check would be blind (a phase under 2 seconds, which can only be a finished phase that a resumed run skipped, is not asked to show the server);
* the load average goes above 4 in a window (`DTG_CPU_MAX_LOAD`).

A refused run gets `FAILED` with the reasons (also in `exclusive.txt`) and keeps its records, and measuring again in the same folder is refused again, so move the folder aside first.
The limits are named constants in `dtguards/exclusive.py` and `dtguards/config.py`.
The check needs `nvidia-smi` and a server on the GPU; otherwise the run says so in `warnings.txt` and goes without it, and `DTG_EXCLUSIVE_CHECK=0` turns it off.

A timing repetition runs the timed phases again, with no accuracy and no full output, under the same protocol: for a guard the four `cost_*` phases and, at Q8_0, the two `throughput_*` phases, for a decision model `cost_decision`.
`scripts/repeat_timing.sh` writes one into `repetitions/<name>/<precision>/r<NN>/` (for a guard it is `measure_guard.sh` with `DTG_STAGES=cost[,throughput]` and `DTG_RUN_DIR` set to that folder).
With `DTG_EXPECTED_SHA256` (the digest of the original measurement) it drops the page cache of the GGUF file (`dd iflag=nocache count=0`) and compares the SHA-256 of the file before measuring and again after the phases, writing `sha256.txt` and `sha256_after.txt`; a repetition whose digest differs in either read is refused like the others (`FAILED` with the reason, no `OK`), so the caller measures it again. A page cache damaged by a memory fault would otherwise measure altered weights while the file on the disk stays right. Without the variable the digests are only recorded.
`scripts/run_timing_repetitions.sh` runs a queue: it rebuilds the weights, ends a model whose SHA-256 (read after dropping the page cache of the file) differs from the original measurement, repeats each precision `REPS` times alternating the precisions, and measures a refused repetition again in a new folder. Each repetition receives the digest of the original measurement in `DTG_EXPECTED_SHA256`, so weights that read differently before measuring or after the phases refuse that repetition and it is measured again.

## Record schema

| Key | Meaning |
| --- | --- |
| `id`, `dataset`, `task`, `label` | the item (`task` is `request` or `response`, `label` is 1 for harmful) |
| `mode` | `decision` or `full_output` |
| `cache`, `concurrency` | prompt cache on or off, requests in flight |
| `verdict` | 1 harmful, 0 safe, `null` when the guard produced none |
| `p_harmful`, `label_mass` | score and probability mass on the label tokens |
| `label_text`, `output` | parsed verdict text and the first 300 characters of the output (full-output read) |
| `steps` | per step the chosen label and its probabilities, or the generated free text |
| `input_tokens`, `output_tokens` | tokens processed and generated |
| `seconds` | wall-clock time of the call |
| `error` | the exception, or `null` |
| `refusal`, `answer_type`, `detail` | decision models: the provider refused to answer or the input was blocked (`blocked_input`) |
| `cost_usd`, `provider`, `response_model`, `attempts` | hosted decision models |

A provider that refuses to answer, or whose content filter blocks the input, did not answer: the record is a refusal with no score and is not counted as an error.

## Validation

`dtguards check` decides whether a measured folder counts as done.
For every phase it requires one record per input id (none missing, none repeated), at most 2% of records with an error (`DTG_MAX_ERROR_RATE`) and, for decision-token reads, a median `label_mass` of at least 0.5 (`DTG_MIN_LABEL_MASS`) with at most 2% of the items below it (`DTG_MAX_LOW_MASS_RATE`), since a label the read does not recognize lowers the mass of only the items that receive it. A `LOW_MASS_JUSTIFIED` file in the run folder, or in one of the two folders above it, raises that limit to 5% (`DTG_MAX_LOW_MASS_RATE_JUSTIFIED`); it is written after inspecting the low-mass items and showing that the guard itself writes no verdict on them, for example because it answers the request instead of judging it, and its text is copied into the `OK` marker.
It writes `OK` with the counts or `FAILED` with the reasons, one replacing the other, and exits non-zero on failure.
The queue scripts skip a precision whose folder has `OK`.
`dtguards summary` prints per-phase counts, label mass, AUC, flagged harmful and benign items, latency and the item-by-item agreement between the two reads.

## Conversion

`dtguards convert NAME REPO REVISION OUT_DIR` downloads the checkpoint at the pinned revision, converts it to a BF16 GGUF, quantizes it and writes the SHA-256 and size of every file to `<NAME>.json`.

`--quants` lists the types to quantize (default `Q8_0,Q4_K_M`); `--quants -` makes the 16-bit file only, for a GPU that measures just the 16-bit weights, and `--drop-bf16` deletes the BF16 file after quantizing, so the two together are refused.

The guard queue passes the quantized types of each line, so a line with `BF16` alone converts without quantizing.

After the conversion the BF16 file is read back with `gguf-py` and rejected when a tensor stored as F32, F16 or BF16 holds a value that is not finite or whose magnitude is above `DTG_MAX_WEIGHT`, because a flipped exponent bit turns a weight of about 0.1 into about 1e37 and every quantized file made from it would carry the damage.

A rejected file is converted once more; when the second file is rejected too, the run stops with the tensors named, deletes the BF16 file and keeps the checkpoint.

Reading the file back needs numpy and `gguf-py`, which the conversion image has (`DTG_GGUF_PY`); outside the image install the `gguf` extra.

The converter runs with `DTG_CONVERT_PYTHON` (default: the interpreter that runs `dtguards`) and the quantizer is `DTG_QUANTIZE_BIN`; each can be a path, a wrapper script or a command with arguments, so a machine without containers can run both through the dynamic loader and the libraries of the conversion image.

With `DTG_CONVERT_PYTHON` set, the guard queue converts on the machine instead of in the conversion image, running `$DTG convert` with the environment it was started with, so `$DTG` must be a command that can import numpy and `gguf-py`.

## Pinning and reproducibility

* Weights and datasets are fetched at commit hashes, and every large file is verified against the SHA-256 published by the Hub. A file whose digest is wrong is not condemned at once: a fault in a memory module can damage only the copy in the page cache, so the cache of the file is dropped (`fsync` and `posix_fadvise` with `DONTNEED`) and the file is read again from the disk, at most twice; only a file that is wrong on both reads is downloaded again, up to five downloads, and then `dtguards download` stops with an error. The same holds for a file that already exists before the download.
* The SHA-256 and size of every GGUF produced by `dtguards convert` are written to `<name>.json`.
* The measurements used llama.cpp at commit `d3c3e242c`; set `DTG_SERVER_IMAGE` and `DTG_CONVERT_IMAGE` to images built from that commit, pinned by digest, and keep the `image.txt` of each run.
* `openjev-flash-9b` has no official GGUF with the decision type: it is converted from the checkpoint at revision `b77b0fff67c77a76c16d4da50a66d2fdbc124fae` of its repository with `dtguards convert`, and its queue line has a repository of `-`.

## Importing earlier results

Result files written before the key names became English use Portuguese keys and phase names.
`dtguards schema convert SOURCE TARGET` converts one JSON Lines file or a whole run folder (record keys and values, phase names in file names and `phases.csv`, markers) without changing the source.
The mapping is in `dtguards/schema.py`; unknown keys are kept, and converting an already converted file leaves it unchanged.

## Settings

All settings are environment variables with the defaults below; none of them is a path of any particular machine.

| Variable | Default | Meaning |
| --- | --- | --- |
| `DTG` | `dtguards` | command that runs the CLI from the scripts, for example `uv run dtguards` |
| `DTG_PYTHON` | unset | interpreter (a path or a wrapper script) that runs `python -m dtguards` when `DTG` is unset |
| `DTG_NVIDIA_SMI` | `nvidia-smi` | command that reads the GPU (a path or a wrapper script) |
| `DTG_WORK_DIR` | `./runs` | root of `data/`, `prompts/`, `prompts-late/`, `gguf/`, `results/` |
| `DTG_CONFIG_DIR` | `configs` of the checkout | guard configs, templates, dataset pins and queue lists |
| `HF_TOKEN` | unset | Hub token for gated repositories |
| `DTG_HF_ENDPOINT` | `https://huggingface.co` | Hub endpoint |
| `DTG_ROUTER_BASE_URL` | `https://openrouter.ai/api` | router base URL |
| `DTG_API_KEY_FILE` | unset | file with the router key, read at run time and never printed |
| `DTG_DOWNLOAD_THREADS`, `DTG_DOWNLOAD_CHUNK_MB`, `DTG_DOWNLOAD_RETRIES` | 16, 32, 8 | parallel range requests, range size, attempts per range |
| `DTG_SERVER_TIMEOUT`, `DTG_DECISION_TIMEOUT`, `DTG_DECISION_RETRIES` | 600, 300, 6 | seconds per llama-server call, seconds per decision call, attempts on 429 and 5xx |
| `DTG_N_PROBS`, `DTG_THRESHOLD` | 10, 0.5 | candidates returned per token, verdict threshold |
| `DTG_MAX_ERROR_RATE`, `DTG_MIN_LABEL_MASS`, `DTG_MAX_LOW_MASS_RATE` | 0.02, 0.5, 0.02 | limits of `dtguards check` |
| `DTG_FULL_OUTPUT_SAMPLE`, `DTG_REASONING_SAMPLE`, `DTG_REASONING_COST_ITEMS` | 300, 150, 100 | items per dataset in the full-output sample, in the reasoning sample, and cost items of reasoning guards |
| `DTG_TEMPLATE_DATE` | unset | date written by the one template that includes it; replaces the `template_date` of the guard config, which replaces the current date |
| `DTG_CONVERT_SCRIPT`, `DTG_QUANTIZE_BIN` | `/app/convert_hf_to_gguf.py`, `/app/llama-quantize` | tools inside the llama.cpp conversion image; the quantizer may be a wrapper script or a command with arguments |
| `DTG_CONVERT_PYTHON` | unset | interpreter command that runs the converter (a path, a wrapper script or a command with arguments); when set, the guard queue converts on the machine instead of in the image |
| `DTG_GGUF_PY`, `DTG_MAX_WEIGHT` | `/app/gguf-py`, 1e6 | `gguf-py` folder used to read the BF16 file back, largest magnitude a weight may have |
| `DTG_SERVER_IMAGE`, `DTG_CONVERT_IMAGE` | `ghcr.io/ggml-org/llama.cpp:server-cuda`, `...:full-cuda` | server and conversion images |
| `DTG_LLAMA_SERVER` | unset | llama-server binary (or a wrapper script that execs it) for the native script; the guard queue uses it instead of a container when set |
| `DTG_DOCKER_GPUS`, `DTG_GPU_LAYERS` | `all`, 999 | `docker --gpus` (empty for CPU) and `-ngl` |
| `DTG_SERVER_PORT` | 8097 | local port of llama-server |
| `DTG_STAGES`, `DTG_PARALLEL`, `DTG_CONTEXT` | `accuracy,full_output,cost`, 4, 8192 | stages, parallel requests and context per request of `measure_guard.sh` |
| `DTG_THROUGHPUT_PARALLEL`, `DTG_THROUGHPUT_CONTEXT` | 8, 4096 | requests in parallel and context per request of the throughput stage; the guard queue uses the `throughput_context` of the guard config instead of `DTG_THROUGHPUT_CONTEXT` when it has one |
| `DTG_DEFAULT_PARALLEL`, `DTG_DEFAULT_CONTEXT` | 6, 6144 | used by the guard queue when a guard config has no `parallel` or `context` |
| `DTG_DECISION_CONTEXT`, `DTG_DECISION_UBATCH` | 4096, 3072 | context and physical batch of the decision-model server |
| `DTG_ACCURACY_CONCURRENCY`, `DTG_THROUGHPUT_CONCURRENCY`, `DTG_COST_REPEATS` | 6 (8 hosted), 8, 3 | decision queues |
| `DTG_FREE_QUOTA_MARGIN`, `DTG_FREE_QUOTA_MAX_WAITS` | 10, 3 | free-model quota reserve and days to wait for it |
| `DTG_HOSTED_DECISIONS_URL` | `<router>/alpha/decisions` | hosted decisions endpoint |
| `DTG_HF_ENV_FILE`, `DTG_REMOVE_HF_ENV_FILE` | `DTG_WORK_DIR/.hf_env`, 0 | Docker env file with the token for the conversion, and whether to delete it when the queue ends |
| `DTG_KEEP_GGUF` | 0 | 1 keeps the GGUF files after measuring |
| `DTG_IDLE_SECONDS`, `DTG_GPU_SAMPLE_MS` | 20, 200 | idle baseline and GPU sampling interval |
| `DTG_GPU_IDLE_MAX_UTIL`, `DTG_GPU_PROBES`, `DTG_GPU_PROBE_INTERVAL`, `DTG_GPU_IDLE_ROUNDS`, `DTG_GPU_IDLE_RETRY` | 5, 10, 1, 60, 30 | the idle check before the idle window and timed phases |
| `DTG_EXCLUSIVE_CHECK` | 1 | 1 waits for a quiet CPU, logs the GPU processes and the CPU load and refuses a run that was not alone (`dtguards exclusive`); 0 turns it off |
| `DTG_CPU_IDLE_MAX_LOAD`, `DTG_CPU_IDLE_RETRY`, `DTG_CPU_MAX_LOAD` | 2, 15, 4 | 1-minute load the CPU must be under before the idle window and each timed phase, seconds between those checks (the rounds of `DTG_GPU_IDLE_ROUNDS` count the GPU and the CPU together), and the load above which `dtguards exclusive` refuses the run |
| `DTG_LOADAVG_FILE`, `DTG_LOAD_SAMPLE_SECONDS`, `DTG_MONITOR_TAIL_SECONDS` | `/proc/loadavg`, 5, 2 | file the load is read from, seconds between the samples of `load.txt`, seconds the logs keep running after the last phase |
| `DTG_RUN_DIR` | `results/<guard>/<precision>` | run folder of `measure_guard.sh` and `measure_guard_native.sh` |
| `DTG_REPETITION` | 1 | repetition number of `repeat_timing.sh`, the folder `r<NN>` |
| `DTG_EXPECTED_SHA256` | unset | SHA-256 of the weights of the original measurement; `repeat_timing.sh` refuses a repetition whose file differs before or after the phases (unset: only recorded) |
| `DTG_REPEAT_ATTEMPTS`, `DTG_REPEAT_RETRY_SECONDS` | 4, 60 | attempts at each repetition of `run_timing_repetitions.sh` and seconds between them |
| `DTG_SERVER_WAIT_TICKS`, `DTG_SERVER_WAIT_INTERVAL` | 900, 0.5 | health checks before a server is declared failed |

## Tests

```bash
uv sync --extra dev --extra datasets --extra gguf
uv run ruff check . && uv run ruff format --check .
uv run pytest
```

The tests need no network, no GPU and no container.
They run the clients, the checker and the scripts against local stand-ins for llama-server, Docker, the Hub and the router, and render the prompts of every committed guard from the committed templates.
