"""Fixed, reproducible samples of the item set.

Methodological decision: the sample of a dataset is its ``n`` items with the smallest SHA-1 of the item id,
so the draw is deterministic, does not depend on the order of the file, and the same ids are chosen for every
guard. The full-output read is expensive (the guard writes text), so it runs on such a sample of each dataset
while the decision-token read runs on every item.
"""

from __future__ import annotations

import hashlib
import logging
from collections.abc import Iterable, Sequence
from pathlib import Path

from dtguards.jsonl import Record, read_jsonl, write_jsonl

logger = logging.getLogger(__name__)

COST_DATASET = "jbb"
FULL_OUTPUT_SUFFIX = "-full_output.jsonl"
COST_SUFFIX = "-cost.jsonl"
REASONING_KEY = "full_output_prompt"


def sample_key(item_id: str) -> str:
    """Hex SHA-1 of an item id: the sort key of the draw."""
    return hashlib.sha1(item_id.encode("utf-8")).hexdigest()


def sample_items(items: Iterable[Record], n: int) -> list[Record]:
    """Up to ``n`` items of each dataset, chosen by the smallest ``sample_key``; keeps the input order."""
    items = list(items)
    ids_by_dataset: dict[str, list[str]] = {}
    for item in items:
        ids_by_dataset.setdefault(item["dataset"], []).append(item["id"])
    chosen: set[str] = set()
    for ids in ids_by_dataset.values():
        chosen.update(sorted(ids, key=sample_key)[:n])
    return [item for item in items if item["id"] in chosen]


def write_sample(items_path: Path, n: int, out_path: Path) -> int:
    """Write the fixed sample of an items file; returns the number of items."""
    return write_jsonl(out_path, sample_items(read_jsonl(items_path), n))


def _first_line_has_reasoning(path: Path) -> bool:
    if not path.exists():
        return False
    with open(path, encoding="utf-8") as handle:
        return REASONING_KEY in handle.readline()


def resample_full_output(prompts_dir: Path, n: int, names: Sequence[str] | None = None) -> dict[str, str]:
    """Rewrite ``<name>-full_output.jsonl`` from ``<name>.jsonl`` for each guard; returns a status per guard.

    Guards that reason before the verdict keep their own sample (their prompts carry a longer
    ``full_output_prompt`` that only the prompt builder can write), so they are left untouched.
    """
    if names is None:
        names = sorted(
            path.name[: -len(".jsonl")]
            for path in prompts_dir.glob("*.jsonl")
            if not path.name.endswith((FULL_OUTPUT_SUFFIX, COST_SUFFIX))
        )
    status: dict[str, str] = {}
    for name in names:
        target = prompts_dir / f"{name}{FULL_OUTPUT_SUFFIX}"
        if _first_line_has_reasoning(target):
            status[name] = "kept: sample with reasoning prompts"
            continue
        if _first_line_has_reasoning(prompts_dir / f"{name}{COST_SUFFIX}"):
            status[name] = "skipped: reasoning guard without its own sample, build its prompts first"
            continue
        items = read_jsonl(prompts_dir / f"{name}.jsonl")
        if items and REASONING_KEY in items[0]:
            status[name] = "skipped: reasoning prompts"
            continue
        sample = sample_items(items, n)
        write_jsonl(target, sample)
        status[name] = f"{len(sample)} items in the full-output sample"
    for name, message in status.items():
        logger.info("%s: %s", name, message)
    return status
