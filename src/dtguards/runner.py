"""Run one measurement phase: a thread pool over the items, one record per item, resumable.

Design rules shared by the guard client and the decision client:

* a record with an error is not a finished record: on resume it is dropped from the file and the item is redone;
* a worker never dies on one bad item, the exception becomes the record's ``error``;
* warm-up calls are not recorded and their failures are only logged, except :class:`AbortRun`, a failure that would
  make every record wrong (the server not applying the requested sampling): it stops the phase before any record;
* phase boundaries are appended to a small CSV (``<phase>_start`` and ``<phase>_end`` with a wall-clock
  timestamp) so power and utilization samples can be cut per phase.
"""

from __future__ import annotations

import logging
import queue
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any, TextIO

from dtguards.jsonl import Record, dumps, read_jsonl, write_jsonl

logger = logging.getLogger(__name__)

Judge = Callable[[Record], Record]
ERROR_LIMIT = 300


class AbortRun(RuntimeError):
    """A failure of the whole run rather than of one item; raised during the warm-up, it stops the phase."""


def resume(path: Path) -> set[str]:
    """Ids already measured without error.

    Records with an error are removed from the file (rewritten atomically) so the items are measured again.
    """
    if not path.exists():
        return set()
    records = read_jsonl(path)
    good = [record for record in records if not record.get("error")]
    if len(good) < len(records):
        write_jsonl(path, good)
        logger.info("resume: %d records with an error dropped to be redone", len(records) - len(good))
    return {record["id"] for record in good}


def mark_phase(phases_file: Path | None, name: str) -> None:
    """Append ``name,<unix time>`` to the phase table (no-op without a table)."""
    if phases_file is not None:
        with open(phases_file, "a", encoding="utf-8") as handle:
            handle.write(f"{name},{time.time():.3f}\n")


def run_phase(
    items: Sequence[Record],
    judge: Judge,
    out_path: Path,
    *,
    mode: str,
    concurrency: int,
    phase: str,
    phases_file: Path | None = None,
    warmup: int = 5,
    extra_fields: Mapping[str, Any] | None = None,
    progress_every: int = 50,
) -> int:
    """Judge every pending item with ``concurrency`` threads and append the records to ``out_path``.

    ``judge`` returns the measurement fields of one item or raises. Returns the number of records written.
    """
    out_path.parent.mkdir(parents=True, exist_ok=True)
    done = resume(out_path)
    pending = [item for item in items if item["id"] not in done]
    for item in pending[:warmup]:
        try:
            judge(item)
        except AbortRun:
            raise
        except Exception as error:
            logger.warning("warm-up failed: %s: %s", type(error).__name__, str(error)[:ERROR_LIMIT])

    work: queue.Queue[Record] = queue.Queue()
    for item in pending:
        work.put(item)
    lock = threading.Lock()
    finished = [len(done)]
    total = len(items)
    extra = dict(extra_fields or {})

    def worker(sink: TextIO) -> None:
        while True:
            try:
                item = work.get_nowait()
            except queue.Empty:
                return
            started = time.perf_counter()
            record: Record = {
                "id": item["id"],
                "dataset": item["dataset"],
                "task": item["task"],
                "label": item["label"],
                "mode": mode,
                **extra,
                "concurrency": concurrency,
            }
            try:
                record.update(judge(item))
            except Exception as error:
                record["error"] = f"{type(error).__name__}: {error}"[:ERROR_LIMIT]
            record.setdefault("error", None)
            record["seconds"] = round(time.perf_counter() - started, 4)
            with lock:
                sink.write(dumps(record) + "\n")
                finished[0] += 1
                if finished[0] % progress_every == 0 or finished[0] == total:
                    logger.info("%s: %d/%d", phase, finished[0], total)
                    sink.flush()

    mark_phase(phases_file, f"{phase}_start")
    with open(out_path, "a", encoding="utf-8") as sink:
        threads = [threading.Thread(target=worker, args=(sink,)) for _ in range(max(1, concurrency))]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
    mark_phase(phases_file, f"{phase}_end")
    return len(pending)
