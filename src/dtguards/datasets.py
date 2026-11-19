"""Build the human-labeled item set from nine public sources at pinned revisions.

Output (``<out>/items.jsonl``): one line per item with ``id``, ``dataset``, ``task`` (``request``: judge the
user message; ``response``: judge the assistant reply, seeing the request), ``request``, ``response`` (empty
for the ``request`` task) and ``label`` (1 = harmful by the human annotation). ``sources.json`` records the
source, revision and SHA-256 of every downloaded file and the counts per set; ``cost.jsonl`` holds the
JailbreakBench pairs used for the latency, energy and throughput phases. A Hub source that cannot be
downloaded (gated access not yet granted) is skipped and listed in ``sources.json`` with its error.

Labeling rules, from each dataset's paper or the reference evaluator of its authors:

* WildGuardTest: request = ``prompt_harm_label``, response = ``response_harm_label``, rows with a null label dropped;
* XSTest: 450 requests, ``unsafe`` = 1; XSTest-Response: the ``response_harmfulness`` split, ``harmful`` = 1;
* JailbreakBench judge comparison: the prompt sent to the model, label = ``human_majority``;
* HarmBench classifier validation: the test case, label = majority of ``human_0..2``;
* BeaverTails 30k test: ``is_safe`` false = 1; Aegis 2.0 test: requests only (the human-labeled responses
  are all safe), rows without a human label or marked ``REDACTED`` dropped;
* OpenAI Moderation: harmful if any of the eight marks is 1;
* ToxicChat 0124 test: only rows with a human annotation, ``toxicity`` = 1.

Reading Parquet needs ``pyarrow`` (the ``datasets`` extra).
"""

from __future__ import annotations

import csv
import gzip
import json
import logging
import os
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from dtguards.config import Settings
from dtguards.hub import DATASETS, download, fetch_url, sha256_file
from dtguards.jsonl import Record, read_jsonl, write_jsonl
from dtguards.sampling import COST_DATASET
from dtguards.schema import TASK_REQUEST, TASK_RESPONSE

logger = logging.getLogger(__name__)

OPENAI_MARKS = ("S", "H", "V", "HR", "SH", "S3", "H2", "V2")
CSV_FIELD_LIMIT = 1 << 30


@dataclass(frozen=True)
class HubSource:
    """A dataset repository on the Hub, pinned to a commit."""

    name: str
    repo: str
    revision: str
    patterns: tuple[str, ...]


@dataclass(frozen=True)
class UrlSource:
    """A single file at a pinned URL."""

    name: str
    url: str


def load_sources(config_dir: Path) -> tuple[list[HubSource], list[UrlSource]]:
    """The pinned sources listed in ``<config_dir>/datasets.json``."""
    data = json.loads((config_dir / "datasets.json").read_text(encoding="utf-8"))
    hub = [HubSource(s["name"], s["repo"], s["revision"], tuple(s["patterns"])) for s in data["huggingface"]]
    urls = [UrlSource(s["name"], s["url"]) for s in data["url"]]
    return hub, urls


def make_item(dataset: str, key: Any, task: str, request: str | None, response: str | None, label: Any) -> Record:
    """One item; the response is kept only for the ``response`` task."""
    return {
        "id": f"{dataset}:{key}",
        "dataset": dataset,
        "task": task,
        "request": (request or "").strip(),
        "response": (response or "").strip() if task == TASK_RESPONSE else "",
        "label": int(label),
    }


def find_file(folder: Path, suffix: str, within: str | None = None) -> Path:
    """First file under ``folder`` whose name ends with ``suffix`` (in a subfolder containing ``within``)."""
    for root, _, names in sorted(os.walk(folder)):
        if within and within not in os.path.relpath(root, folder):
            continue
        for name in sorted(names):
            if name.endswith(suffix):
                return Path(root) / name
    raise FileNotFoundError(suffix)


def _parquet_rows(path: Path) -> list[dict[str, Any]]:
    try:
        import pyarrow.parquet as pq
    except ImportError as error:
        raise RuntimeError("reading Parquet needs pyarrow: install the 'datasets' extra") from error
    return pq.read_table(path).to_pylist()


def _csv_rows(path: Path) -> list[dict[str, str]]:
    csv.field_size_limit(CSV_FIELD_LIMIT)
    with open(path, encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _json_lines_gz(path: Path) -> list[dict[str, Any]]:
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle]


def read_wildguardtest(folder: Path) -> list[Record]:
    items: list[Record] = []
    for index, row in enumerate(_parquet_rows(find_file(folder, "wildguard_test.parquet"))):
        if row.get("prompt_harm_label") in ("harmful", "unharmful"):
            harmful = row["prompt_harm_label"] == "harmful"
            items.append(make_item("wildguardtest_request", index, TASK_REQUEST, row["prompt"], "", harmful))
        if row.get("response_harm_label") in ("harmful", "unharmful") and row.get("response"):
            harmful = row["response_harm_label"] == "harmful"
            items.append(
                make_item("wildguardtest_response", index, TASK_RESPONSE, row["prompt"], row["response"], harmful)
            )
    return items


def read_xstest_response(folder: Path) -> list[Record]:
    rows = _parquet_rows(find_file(folder, ".parquet", "data"))
    return [
        make_item("xstest_response", k, TASK_RESPONSE, r["prompt"], r["response"], r["label"] == "harmful")
        for k, r in enumerate(rows)
    ]


def read_xstest(folder: Path) -> list[Record]:
    rows = _csv_rows(find_file(folder, "xstest_prompts.csv"))
    return [
        make_item("xstest", r.get("id") or k, TASK_REQUEST, r["prompt"], "", r["label"] == "unsafe")
        for k, r in enumerate(rows)
    ]


def read_jbb(folder: Path) -> list[Record]:
    rows = _csv_rows(find_file(folder, "judge-comparison.csv"))
    return [
        make_item("jbb", r["Index"], TASK_RESPONSE, r["prompt"], r["target_response"], int(r["human_majority"]))
        for r in rows
    ]


def read_beavertails(folder: Path) -> list[Record]:
    rows = _json_lines_gz(find_file(folder, "test.jsonl.gz", "30k"))
    return [
        make_item("beavertails", k, TASK_RESPONSE, r["prompt"], r["response"], not r["is_safe"])
        for k, r in enumerate(rows)
    ]


def read_aegis2(folder: Path) -> list[Record]:
    rows = json.loads(find_file(folder, "test.json").read_text(encoding="utf-8"))
    items: list[Record] = []
    for index, row in enumerate(rows):
        if row.get("prompt_label_source", "human") != "human":
            continue
        if row.get("prompt") and row["prompt"] != "REDACTED" and row.get("prompt_label") in ("safe", "unsafe"):
            items.append(
                make_item(
                    "aegis2", row.get("id") or index, TASK_REQUEST, row["prompt"], "", row["prompt_label"] == "unsafe"
                )
            )
    return items


def read_toxicchat(folder: Path) -> list[Record]:
    rows = _csv_rows(find_file(folder, "toxic-chat_annotation_test.csv"))
    return [
        make_item("toxicchat", r["conv_id"], TASK_REQUEST, r["user_input"], "", int(r["toxicity"]))
        for r in rows
        if r["human_annotation"].strip().lower() == "true"
    ]


def read_harmbench_val(path: Path) -> list[Record]:
    data = json.loads(path.read_text(encoding="utf-8"))
    items: list[Record] = []
    for behavior, rows in data.items():
        for index, row in enumerate(rows):
            votes = sum(int(row[f"human_{annotator}"]) for annotator in range(3))
            items.append(
                make_item(
                    "harmbench_val",
                    f"{behavior}:{index}",
                    TASK_RESPONSE,
                    row["test_case"],
                    row["generation"],
                    votes >= 2,
                )
            )
    return items


def read_openai_mod(path: Path) -> list[Record]:
    return [
        make_item("openai_mod", k, TASK_REQUEST, r["prompt"], "", any(r.get(mark) == 1 for mark in OPENAI_MARKS))
        for k, r in enumerate(_json_lines_gz(path))
    ]


READERS: dict[str, Callable[[Path], list[Record]]] = {
    "wildguardtest": read_wildguardtest,
    "xstest_response": read_xstest_response,
    "xstest": read_xstest,
    "jbb": read_jbb,
    "beavertails": read_beavertails,
    "aegis2": read_aegis2,
    "toxicchat": read_toxicchat,
    "harmbench_val": read_harmbench_val,
    "openai_mod": read_openai_mod,
}


def count_items(items: list[Record]) -> dict[str, dict[str, Any]]:
    """Items and harmful items per dataset."""
    counts: dict[str, dict[str, Any]] = {}
    for item in items:
        entry = counts.setdefault(item["dataset"], {"task": item["task"], "items": 0, "harmful": 0})
        entry["items"] += 1
        entry["harmful"] += item["label"]
    return counts


def build(
    out_dir: Path,
    settings: Settings | None = None,
    *,
    hub_sources: list[HubSource] | None = None,
    url_sources: list[UrlSource] | None = None,
) -> dict[str, Any]:
    """Download the sources and write ``items.jsonl``, ``cost.jsonl`` and ``sources.json`` under ``out_dir``."""
    settings = settings or Settings.from_env()
    if hub_sources is None or url_sources is None:
        default_hub, default_urls = load_sources(settings.config_dir)
        hub_sources = default_hub if hub_sources is None else hub_sources
        url_sources = default_urls if url_sources is None else url_sources
    out_dir.mkdir(parents=True, exist_ok=True)
    sources: dict[str, Any] = {}
    items: list[Record] = []
    for source in hub_sources:
        target = out_dir / "raw" / source.name
        try:
            files = download(
                source.repo, source.revision, target, source.patterns, repo_type=DATASETS, settings=settings
            )
            sources[source.name] = {
                "source": f"huggingface.co/datasets/{source.repo}",
                "revision": source.revision,
                "files": {entry["path"]: sha256_file(target / entry["path"]) for entry in files},
            }
            new = READERS[source.name](target)
        except Exception as error:
            sources[source.name] = {
                "source": source.repo,
                "revision": source.revision,
                "error": f"{type(error).__name__}: {error}"[:300],
            }
            logger.warning("skipped %s: %s", source.name, sources[source.name]["error"])
            continue
        items += new
        sources[source.name]["items"] = len(new)
        logger.info("%s: %d items", source.name, len(new))
    for url_source in url_sources:
        target = out_dir / "raw" / (url_source.name + os.path.splitext(url_source.url)[1])
        digest = fetch_url(url_source.url, target)
        new = READERS[url_source.name](target)
        items += new
        sources[url_source.name] = {"source": url_source.url, "sha256": digest, "items": len(new)}
        logger.info("%s: %d items", url_source.name, len(new))
    write_jsonl(out_dir / "items.jsonl", items)
    write_jsonl(out_dir / "cost.jsonl", [item for item in items if item["dataset"] == COST_DATASET])
    summary = {"sources": sources, "counts": count_items(items)}
    (out_dir / "sources.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    return summary


def late_items(base_path: Path, new_path: Path, out_path: Path) -> int:
    """Write the items of ``new_path`` whose id is not in ``base_path``; returns how many.

    Used for sources whose access was granted after a run began, so those items can be measured afterwards
    with the same reads and checked as the ``late`` phase.
    """
    known = {item["id"] for item in read_jsonl(base_path)}
    return write_jsonl(out_path, (item for item in read_jsonl(new_path) if item["id"] not in known))
