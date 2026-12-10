# dtguards: decision-token measurement of LLM safety guards

A safety guard is a language model that reads a request, or a request and a response, and writes a verdict such as `safe` or `unsafe`, and that verdict is fixed by the first token it writes after a known prefix. `dtguards` runs each guard on a llama.cpp server in two ways, generating its official output and parsing the verdict, or forcing the known prefix and reading the probability of the decision token in one pass, and it measures what changes between the two reads: verdicts, accuracy against human labels, latency, throughput, GPU energy and memory, with BF16, Q8_0 and Q4_K_M weights and with and without the prompt prefix cache. The same measurement is applied to decision models, open ones served by llama.cpp and hosted ones called through one router API, which answer a yes-or-no question with a probability and write no text. The measurements cover 26 guards (25 in the paper's results, since OpenGuardrails 4B fails the run check) and 40 decision models on 14,688 human-labeled items from 10 public test sets.

**For the artifact evaluation, this README is the only file you need to read.** The other Markdown files in the repository are complementary: [docs/protocol.md](docs/protocol.md) gives the full measurement protocol (scoring, phases, record schema, validation rules) and the list of every environment setting.

## README structure

| Section | What it covers |
| --- | --- |
| [Considered badges](#considered-badges) | The four artifact badges and what this repository offers for each |
| [Basic information](#basic-information) | Operating system, Python, GPU, RAM and disk, and the parts that need no GPU |
| [Dependencies](#dependencies) | Pinned Python packages, llama.cpp images or binaries, how datasets and weights are fetched |
| [Security concerns](#security-concerns) | What runs locally, where keys are read from, network use |
| [Installation](#installation) | Clone and install the locked environment |
| [Minimal test](#minimal-test) | One command, no GPU, no network |
| [Experiments](#experiments) | One subsection per measurement the paper reports |
| [Experiments, preparation](#preparation-data-and-prompts) | Build the items and the prompts all experiments read |
| [Experiments, main claim](#main-claim-decision-token-agreement-and-accuracy-of-one-guard) | Decision-token agreement and accuracy of one guard |
| [Experiments, cost](#cost-with-and-without-the-prefix-cache) | Cost phases with and without the prefix cache |
| [Experiments, weight formats](#weight-formats) | BF16, Q8_0 and Q4_K_M |
| [Experiments, open decision models](#open-decision-model-queue) | Decision models served by llama.cpp |
| [Experiments, hosted decision models](#hosted-decision-model-queue) | Decision models called through the router API |
| [Experiments, timing repetitions](#timing-repetitions-and-exclusive-use) | The timed phases measured again, and the refusal of a run that was not alone on the machine |
| [Citation](#citation) | Reference and BibTeX |
| [License](#license) | MIT |

## Considered badges

* **Available:** the code, the pinned configurations (model revisions, dataset revisions, chat templates) and the protocol are in this repository under the MIT license; weights and datasets are not redistributed and are fetched at pinned revisions, and a DOI-bearing archive is not part of this repository.
* **Functional:** `uv run pytest` runs the test suite offline, including all seven measurement scripts end to end against local stand-ins for Docker, llama-server, the Hugging Face Hub and the router, and the CI repeats it with linting on Python 3.10 and 3.12; no test loads a real model, so the measurements themselves need the GPU hardware described below.
* **Sustainable:** the package has a `src` layout, type information (`py.typed`), a locked environment (`uv.lock`), ruff lint and format checks in the CI, and every setting comes from a `DTG_*` environment variable with a documented default, with no host path in the code.
* **Reproducible:** every model and dataset is fetched at a commit hash and checked against the SHA-256 published by the Hub, each run records its server image or binary and the digest of its weights (or the conversion record), and a run counts as done only after `dtguards check` finds one record per input and writes `OK`; latency, energy and throughput depend on the hardware, and hosted models are served by third parties and can change after the runs of the paper.

## Basic information

| Item | Requirement |
| --- | --- |
| Operating system | Linux with `bash`, `curl` and GNU coreutils (the hosted queue also needs GNU `date`) and `top` from procps, which names the busiest process in the CPU load log; the CI runs on Ubuntu 24.04 |
| Python | 3.10, 3.11 or 3.12 (`requires-python = ">=3.10,<3.13"`); the CI runs 3.10 and 3.12 |
| GPU | For the measurements: an NVIDIA GPU, `nvidia-smi` (without it the run still works and lacks the power and memory columns), and Docker with the NVIDIA runtime or a `llama-server` binary. Reference hardware of the paper: two 16 GB RTX 5080 GPUs and one 24 GB RTX A5500; the 24 GB card ran the 16-bit weights of the 7B to 9B guards and the two decision models above 9B in 4-bit |
| RAM | Not measured for this artifact |
| Disk | One model at a time: the downloaded checkpoint, its BF16 GGUF file and the quantized files exist together during the conversion, so reserve about three times the BF16 size of the largest model (an estimate from the order of the steps in `src/dtguards/convert.py`, not measured), plus the datasets and the results. The GGUF files are deleted after each model unless `DTG_KEEP_GGUF=1` |

These parts need no GPU: the test suite, the configuration checks, the dataset and prompt preparation (`dtguards datasets build`, `dtguards sample`, `dtguards prompts build`), reading finished runs (`dtguards check`, `dtguards summary`), and the hosted decision-model queue, whose models run on the provider's side (it needs the router key and a network connection).

## Dependencies

The Python environment is locked in `uv.lock`; the standard library alone does the downloads and the HTTP calls.

| Package | Pinned in `pyproject.toml` | Locked in `uv.lock` | Used for |
| --- | --- | --- | --- |
| `jinja2` | `==3.1.6` | 3.1.6 (with `markupsafe` 3.0.4) | rendering the chat templates of the guards |
| `pyarrow` (extra `datasets`) | `>=17,<23` | 22.0.0 | reading the Parquet files of the datasets |
| `gguf` (extra `gguf`) | `>=0.10,<1` | 0.19.0 | reading a converted GGUF file back to reject non-finite weights |
| `numpy` (extra `gguf`) | `>=1.26,<3` | 2.2.6 (Python 3.10), 2.4.6 (3.11), 2.5.5 (3.12) | same |
| `pytest` (extra `dev`) | `>=8,<9` | 8.4.2 | tests |
| `ruff` (extra `dev`) | `>=0.8,<1` | 0.17.6 | lint and format |
| `hatchling` (build backend) | `>=1.25,<2` | not locked | building the package |

llama.cpp is used through two images or through local binaries, never through Python:

* Server: `ghcr.io/ggml-org/llama.cpp:server-cuda` by default (`DTG_SERVER_IMAGE`), started by `scripts/measure_guard.sh` and `scripts/run_decision_queue.sh`; or a `llama-server` binary named by `DTG_LLAMA_SERVER`, used by `scripts/measure_guard_native.sh` and by `scripts/run_guard_queue.sh` when the variable is set.
* Conversion: `ghcr.io/ggml-org/llama.cpp:full-cuda` by default (`DTG_CONVERT_IMAGE`), which carries `convert_hf_to_gguf.py`, `gguf-py` and `llama-quantize`; on a machine without containers, `DTG_CONVERT_PYTHON`, `DTG_CONVERT_SCRIPT` and `DTG_QUANTIZE_BIN` name the same three tools.
* Pin: the default image tags move, so the scripts do not pin a digest. The measurements of the paper used the llama.cpp server build 12464 (commit `d3c3e242c`), served from `ghcr.io/ggml-org/llama.cpp@sha256:ae96e52f8b2106ea82bad786ee2d08bb9b0a8c93403df9c27ae1bf065a118089`; to repeat them, give that digest to `DTG_SERVER_IMAGE` (or build the images or the binary from that commit). Every run writes `image.txt` with the image or binary version it used.

Datasets and weights are fetched by the code and never committed:

* `dtguards datasets build` downloads the nine sources listed in `configs/datasets.json` (seven Hub datasets and two files from public GitHub repositories, each at a pinned commit) and writes the SHA-256 of every file to `sources.json`.
* The guard queue downloads the official weights of each guard at the commit hash in `configs/guards.tsv` (through `dtguards convert`) and converts them to GGUF; the decision queue downloads the official GGUF files at the commit hash in `configs/decision_local.tsv` (through `dtguards download`). Every large file is checked against the SHA-256 the Hub publishes for it, reading it from the disk after dropping its page cache (a wrong digest is read once more before the file is downloaded again, up to five downloads).
* Gated repositories (for example the Llama Guard 3 and ShieldGemma weights and the WildGuardMix dataset) need your own Hugging Face account, with their terms accepted, and your own token at download time: put it in `HF_TOKEN`, and for the conversion run in a container put `HF_TOKEN=<token>` in the file `runs/.hf_env` (`DTG_HF_ENV_FILE`). A dataset source that cannot be downloaded is skipped and listed with its error in `sources.json`, so the item count then differs from the 14,688 items of the paper.
* The chat template of every guard is committed under `configs/templates/` at the revision of its weights, so no template is fetched during an experiment.

## Security concerns

* Everything runs locally except the downloads (Hugging Face Hub and the two pinned GitHub files) and, for the hosted queue, the calls to the router API; the llama.cpp servers listen on `127.0.0.1` only.
* The router key is read at run time from the file named by `DTG_API_KEY_FILE` and is never printed or written; the Hugging Face token comes from `HF_TOKEN` or from the Docker env file in the work directory, which `DTG_REMOVE_HF_ENV_FILE=1` deletes when the queue ends. `.gitignore` excludes key files, `.env` files and `runs/`.
* The hosted queue sends the items of the test sets, which contain harmful requests and responses from public safety benchmarks, to a third-party API and spends credits of the router account (the exact cost of each call is written to the results).
* The scripts start Docker containers with `--gpus all`, mount the model folder read-only in the server container, and delete only the GGUF files they produced (unless `DTG_KEEP_GGUF=1`) and, when asked, the token env file.

## Installation

Download the repository from https://anonymous.4open.science/r/decision-token-guards/ (the download button gives a zip) and unpack it, then run the commands from its root. `uv` installs the locked environment (the project was developed with uv 0.12.3).

```bash
uv sync --locked --extra dev --extra datasets --extra gguf
uv run dtguards --version
```

The last command prints `dtguards 0.1.0`. `uv run dtguards --help` lists the subcommands: `download`, `convert`, `datasets`, `sample`, `templates`, `prompts`, `guard`, `decision`, `check`, `exclusive`, `quota`, `summary` and `schema`.

## Minimal test

```bash
uv run pytest
```

No GPU, network or container is used. The suite runs the guard and decision clients, the checker, the dataset and conversion code and all seven measurement scripts against local stand-ins for llama-server, Docker, the Hub and the router, and it renders the prompts of every committed guard from the committed templates. The expected output is a progress line of dots and a last line of the form `299 passed in N.NNs`; the time depends on the machine and was not measured for this README.

## Experiments

Run every command from the repository root, after the installation. The measurement scripts read their settings from the environment; the commands below use these two variables, set once in the shell:

```bash
export DTG="uv run dtguards" DTG_WORK_DIR=runs
```

`DTG` is the command the scripts use to call the CLI and `DTG_WORK_DIR` is the folder that holds `data/`, `prompts/`, `gguf/`, `results/` and `results-hosted/`. The measurements need the machine to be otherwise idle: before the idle window and each timed phase the scripts wait for GPU utilization under 5% for ten seconds and a 1-minute CPU load under 2 (up to thirty minutes) and then continue and note the other processes in `warnings.txt`, and a run in which another process used the GPU or the load went above 4 during the idle window or a timed phase is refused (`FAILED`, see [Timing repetitions and exclusive use](#timing-repetitions-and-exclusive-use)). All scripts are resumable: a precision or model whose folder holds `OK` is skipped, and a phase file that already has every record is not measured again. The timing of each experiment depends on the model and the GPU and was not measured for this README.

### Preparation: data and prompts

Builds the human-labeled item set from the pinned sources and renders the official prompts of one guard from its committed template.

```bash
uv run dtguards datasets build runs/data
uv run dtguards prompts build runs/data/items.jsonl configs/templates runs/prompts qwen3guard-gen-0.6b
```

* Resources: network, no GPU; time depends on the connection.
* `runs/data/items.jsonl`: one line per item (`id`, `dataset`, `task`, `request`, `response`, `label`, with label 1 for harmful by the human annotation).
* `runs/data/cost.jsonl`: the JailbreakBench pairs used for the latency, energy and throughput phases.
* `runs/data/sources.json`: source, revision and SHA-256 of every downloaded file, the count per set and the error of any skipped source.
* `runs/prompts/qwen3guard-gen-0.6b.jsonl`, `...-full_output.jsonl`, `...-cost.jsonl`: the prompts of all items, of the full-output sample and of the cost set.

### Main claim: decision-token agreement and accuracy of one guard

This is the main claim of the paper: the verdict of a guard can be read as the probability of the decision token after the forced prefix, in one pass over the input, instead of being written and parsed from the generated text. The experiment checks it by comparing the two reads item by item and against the human labels. The command measures one guard (a 0.6B guard, chosen for its size) with Q8_0 weights, the precision that runs the decision-token read on every item and the full-output read on the fixed sample of each dataset.

```bash
awk -F'\t' -v OFS='\t' '$1=="qwen3guard-gen-0.6b" {print $1,$2,$3,"Q8_0"}' configs/guards.tsv > runs/main-claim.tsv
DTG_KEEP_GGUF=1 scripts/run_guard_queue.sh runs/main-claim.tsv
uv run dtguards summary runs/results/qwen3guard-gen-0.6b/Q8_0
```

The first command writes a one-line queue (name, Hub repository, pinned revision, precision). The second downloads the weights at the pinned revision, converts them to GGUF in the conversion image, starts llama-server in a container for each stage, runs the stages `accuracy`, `full_output`, `cost` and `throughput`, and ends with `QUEUE-DONE`. The third prints per-phase counts, label mass, AUC against the human labels, harmful and benign items flagged, latency, and the item-by-item agreement between the two reads.

* Resources: Docker with the NVIDIA runtime and a GPU with enough memory for the model and the context of six parallel requests (6,144 tokens each, the defaults of the queue); network for the download; time depends on the model.
* `runs/results/qwen3guard-gen-0.6b/Q8_0/accuracy.jsonl`: one record per item, decision-token read (`verdict`, `p_harmful`, `label_mass`, `seconds`, `input_tokens`).
* `runs/results/qwen3guard-gen-0.6b/Q8_0/full_output.jsonl`: one record per sampled item, full-output read (`verdict` parsed from `output`, the first 300 characters of the text).
* `runs/results/qwen3guard-gen-0.6b/Q8_0/OK`: written by `dtguards check` with the counts when every phase has one record per input, at most 2% errors and enough label mass; `FAILED` with the reasons otherwise.
* `runs/results/qwen3guard-gen-0.6b/Q8_0/phases.csv`, `gpu.csv`, `apps.csv`, `gpu_info.txt`, `tz.txt`, `image.txt`, `server_p<N>.log`, `server_final.log`: phase start and end times, GPU samples every 200 ms, the processes on the GPU at the start of each phase, GPU model and driver, time zone, server image, and the server logs; `pmon.txt`, `load.txt`, `server_pids.txt` and `exclusive.txt`: what else used the GPU and the CPU during the run, which processes were our servers, and the verdict of the exclusive-use check; `warnings.txt` appears when the machine was not idle or `nvidia-smi` is missing.
* `runs/gguf/qwen3guard-gen-0.6b.json` (SHA-256 and size of each GGUF file), `runs/gguf/qwen3guard-gen-0.6b-Q8_0.gguf` (kept because of `DTG_KEEP_GGUF=1`), `runs/results/log-qwen3guard-gen-0.6b-Q8_0.log`: conversion record, weights and measurement log.

### Cost with and without the prefix cache

Latency of one request at a time with the prompt prefix cache off (`c0`) and on (`c1`), for both reads, on the cost set, and throughput with eight requests in parallel. The Q8_0 run of the previous subsection already runs these stages and writes four cost files and two throughput files; the `summary` command above prints their mean and 95th-percentile latency and generated tokens.

* `cost_full_output_c0.jsonl`, `cost_full_output_c1.jsonl`, `cost_decision_c0.jsonl`, `cost_decision_c1.jsonl`: one record per cost item, with `cache` (false or true), `concurrency`, `seconds`, `input_tokens` and `output_tokens`.
* `throughput_full_output.jsonl`, `throughput_decision.jsonl`: the same items with eight requests in flight and the cache on; the duration of the phase is in `phases.csv`.
* `gpu.csv` and `phases.csv`: cut the power and memory samples per phase to get energy and memory.

To run only these stages on a GGUF file that already exists, select them with `DTG_STAGES` (the stages are `accuracy`, `full_output`, `cost` and `throughput`):

```bash
DTG_STAGES=cost scripts/measure_guard.sh qwen3guard-gen-0.6b Q8_0 runs/gguf/qwen3guard-gen-0.6b-Q8_0.gguf
```

On the folder of the previous run this command only re-checks it, because a phase file that already has every record is not measured again; to measure again, use another `DTG_WORK_DIR` with its own `data` and `prompts`. The same command with `DTG_STAGES=throughput` runs the throughput stage alone. `scripts/measure_guard_native.sh` takes the same arguments and settings and starts the binary named by `DTG_LLAMA_SERVER` instead of a container.

### Weight formats

The same guard with the three GGUF formats. The queue measures Q8_0 with all four stages and the other formats with the `accuracy` and `cost` stages, and it skips the precision that already has `OK`.

```bash
grep '^qwen3guard-gen-0.6b' configs/guards.tsv > runs/weight-formats.tsv
scripts/run_guard_queue.sh runs/weight-formats.tsv
uv run dtguards summary runs/results/qwen3guard-gen-0.6b/Q4_K_M
uv run dtguards summary runs/results/qwen3guard-gen-0.6b/BF16
```

The queue line of this guard lists `Q8_0,Q4_K_M,BF16`, so the run converts the weights again (the Q8_0 folder is skipped), quantizes to Q4_K_M and measures the BF16 file as well.

* Resources: as in the main claim; time depends on the model.
* `runs/results/qwen3guard-gen-0.6b/Q4_K_M/` and `runs/results/qwen3guard-gen-0.6b/BF16/`: `accuracy.jsonl`, the four `cost_*` files and the same side files as the Q8_0 folder, so the formats compare folder against folder.
* The guards of 7B to 9B have `Q8_0,Q4_K_M` in `configs/guards.tsv`. Their 16-bit weights are measured with a queue line that has `BF16` as the only precision, which converts without quantizing and needs a GPU with room for the BF16 file (the paper used the 24 GB card):

```bash
awk -F'\t' -v OFS='\t' '$1=="qwen3guard-gen-8b" {print $1,$2,$3,"BF16"}' configs/guards.tsv > runs/qwen3guard-gen-8b-bf16.tsv
scripts/run_guard_queue.sh runs/qwen3guard-gen-8b-bf16.tsv
```

### Open decision-model queue

Decision models served by llama.cpp answer through the `/v1/systemone` endpoint with a probability and no text. The queue downloads the official GGUF file of each precision, measures it on the same items and deletes it. The example runs the smallest model of `configs/decision_local.tsv` (Q8_0 and BF16).

```bash
awk -F'\t' '$1=="d1-omni-600m"' configs/decision_local.tsv > runs/decision-one.tsv
scripts/run_decision_queue.sh runs/decision-one.tsv
```

The output ends with `measured: d1-omni-600m Q8_0`, `measured: d1-omni-600m BF16` and `QUEUE-DONE`. The full queue is `scripts/run_decision_queue.sh` without an argument. The line of `openjev-flash-9b` has `-` as repository: its GGUF must be produced first with `dtguards convert` into `runs/gguf/openjev-flash-9b/`, otherwise the queue reports `MISSING file` for it and goes on (the checkpoint revision is in `docs/protocol.md`).

The two open decision models above 9 billion parameters are in `configs/decision_local_24gb.tsv` and run only with 4-bit weights, on a 24 GB GPU, one request at a time. The Perplexity Decider v1 27B has no official GGUF file, so it is converted first; together with the 20 models of `configs/decision_local.tsv` they make the 22 open decision models of the paper.

```bash
uv run dtguards convert pplx-decider-v1-27b perplexity-ai/pplx-decider-v1-27b d8c3bd18e31dc1804433d38528b3e770019bf00c runs/gguf/pplx-decider-v1-27b --quants Q4_K_M --drop-bf16
DTG_ACCURACY_CONCURRENCY=1 DTG_THROUGHPUT_CONCURRENCY=1 DTG_DECISION_CONTEXT=3072 scripts/run_decision_queue.sh configs/decision_local_24gb.tsv
```

* Resources: Docker with the NVIDIA runtime, a GPU, network for the download; the queue starts the server three times per precision (context 4,096, batch 3,072); time depends on the model.
* `runs/results/d1-omni-600m/<precision>/accuracy.jsonl`: every item, six requests in parallel.
* `runs/results/d1-omni-600m/<precision>/cost_decision.jsonl` and `throughput_decision.jsonl`: the cost set, one request at a time and eight in parallel.
* `runs/results/d1-omni-600m/<precision>/OK` or `FAILED`, `phases.csv`, `gpu.csv`, `apps.csv`, `gpu_info.txt`, `tz.txt`, `image.txt`, `sha256.txt` (digest of the GGUF file), `download.log`, `measurement.log`, `server_p<N>.log`.
* Each record has `p_harmful` (the probability the model returns for yes), `verdict`, `refusal`, `seconds` and `input_tokens`.

### Hosted decision-model queue

The same questions and items sent to hosted decision models through the router API, one model at a time. The key is read from a file that holds the key or `KEY=value`.

```bash
export DTG_API_KEY_FILE=/path/to/router-key-file
grep '^clef-flash' configs/decision_hosted.tsv > runs/hosted-one.tsv
scripts/run_hosted_queue.sh runs/hosted-one.tsv
```

A paid model runs `accuracy` on every item, `cost_decision` three times (`r1` to `r3`, one request at a time) and `throughput_decision` (eight in parallel). The output ends with `measured: clef-flash` and `QUEUE-DONE`. The two models whose slug ends in `:free` run only `accuracy`, on the fixed sample `runs/data/free_sample.jsonl` (written with `uv run dtguards sample items runs/data/items.jsonl 140 runs/data/free_sample.jsonl`, at most 140 items per dataset), within the daily quota of the account; `uv run dtguards quota` prints the free calls left today and the queue waits for the next UTC day when the quota does not cover the sample. The full queue is `scripts/run_hosted_queue.sh` without an argument.

* Resources: no GPU; network; the credit of the router account, since every call is billed (the cost is written per call); time depends on the provider.
* `runs/results-hosted/clef-flash/accuracy.jsonl`, `cost_decision_r1.jsonl`, `cost_decision_r2.jsonl`, `cost_decision_r3.jsonl`, `throughput_decision.jsonl`: one record per item with `p_harmful`, `verdict`, `refusal` (a provider that refuses or blocks the input counts as a refusal, not as an error), `cost_usd`, `provider`, `response_model`, `attempts` and `seconds`.
* `runs/results-hosted/clef-flash/OK` or `FAILED`, `phases.csv`, `slug.txt` (the model slug), `tz.txt`, `measurement.log`.

### Timing repetitions and exclusive use

Latency and throughput move when something else runs on the machine, so every measurement script logs the GPU processes and the CPU load and refuses a run that was not alone (`dtguards exclusive`; the rules are in [docs/protocol.md](docs/protocol.md#exclusive-use-and-timing-repetitions)), and a repetition mode measures the timed phases again without the accuracy and full-output reads: a guard runs its four `cost_*` phases and, at Q8_0, its two `throughput_*` phases, and a decision model runs `cost_decision`. The example repeats the timed phases of the guard of the main claim twice, on weights rebuilt from the pinned revision:

```bash
scripts/run_timing_repetitions.sh guard 2 runs/main-claim.tsv
```

The script converts the weights again into `runs/gguf-repeat/`, compares the SHA-256 of each file with the conversion record `runs/gguf/qwen3guard-gen-0.6b.json` that the main claim wrote (different weights, or no record, end the model without measuring) and runs the repetitions, each with that digest as `DTG_EXPECTED_SHA256`. One repetition on a file that exists is `DTG_REPETITION=3 scripts/repeat_timing.sh guard qwen3guard-gen-0.6b Q8_0 runs/gguf/qwen3guard-gen-0.6b-Q8_0.gguf`; decision models use `decision` in place of `guard` and the lines of `configs/decision_local.tsv`. With `DTG_EXPECTED_SHA256` set to the digest of the original measurement, a repetition drops the page cache of the GGUF file and compares its SHA-256 before measuring and again after the phases, and is refused (`FAILED` with the reason, no `OK`) when either read differs: a fault in a memory module can flip bits of the cached copy of a file that is right on the disk.

* Resources: those of the measurement it repeats, and a machine that nothing else uses; time depends on the model.
* `runs/repetitions/qwen3guard-gen-0.6b/Q8_0/r01/` and `r02/`: the six `cost_*` and `throughput_*` files, `phases.csv`, `sha256.txt` and `sha256_after.txt` (digest of the weights before measuring and after the phases), the logs of the exclusive-use check (`pmon.txt`, `load.txt`, `server_pids.txt`, `exclusive.txt`), the usual side files, and `OK` or `FAILED`. The output ends with `REPETITIONS-DONE qwen3guard-gen-0.6b Q8_0=2/2` and `QUEUE-DONE`.
* A repetition without `OK` (another process on the GPU, a load above 4, weights whose SHA-256 differs from the original before measuring or after the phases) is moved to `runs/repetitions-refused/` and measured again in a new folder, up to four attempts; `REPETITIONS-INCOMPLETE` names a precision that stayed refused.
* The check needs `nvidia-smi` and a server on the GPU; without them the run says so in `warnings.txt` and goes without it, and `DTG_EXCLUSIVE_CHECK=0` turns it off.

## Citation

Anonymous. Reading the Verdict Instead of Writing It: Decision-Token Inference Across 25 LLM Safety Guards and 40 Decision Models. Under review, 2026.

```bibtex
@misc{anonymous2026reading,
  author = {Anonymous},
  title = {Reading the Verdict Instead of Writing It: Decision-Token Inference Across 25 LLM Safety Guards and 40 Decision Models},
  year = {2026},
  note = {Under review}
}
```

The software has its own citation entry in [CITATION.cff](CITATION.cff).

## License

MIT, see [LICENSE](LICENSE).
