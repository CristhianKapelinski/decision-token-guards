"""JSON Lines input and output shared by every stage.

Writes go to a temporary sibling and are moved into place with ``os.replace``, so a reader never sees a
half-written file even if the process is killed.
"""

from __future__ import annotations

import json
import os
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any

Record = dict[str, Any]


def iter_jsonl(path: str | Path) -> Iterator[Record]:
    """Yield one record per non-empty line."""
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def read_jsonl(path: str | Path) -> list[Record]:
    """Read every record of a JSON Lines file."""
    return list(iter_jsonl(path))


def dumps(record: Record) -> str:
    """One compact line, keeping non-ASCII text readable."""
    return json.dumps(record, ensure_ascii=False)


def write_jsonl(path: str | Path, records: Iterable[Record]) -> int:
    """Atomically write ``records`` to ``path`` and return how many were written."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(target.name + ".tmp")
    count = 0
    with open(temporary, "w", encoding="utf-8") as handle:
        for record in records:
            handle.write(dumps(record) + "\n")
            count += 1
    os.replace(temporary, target)
    return count
