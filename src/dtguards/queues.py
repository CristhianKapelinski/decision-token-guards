"""Read the queue lists and per-guard configs under ``configs/``.

Queue files are whitespace-separated tables (the shell runners read them with ``read``); blank lines and lines
starting with ``#`` are ignored. A guard config is ``configs/guards/<name>.json`` and holds the prompt family,
the number of tokens of the full-output read and, for large guards, the parallelism and the context per request
(``parallel``, ``context``, and ``throughput_context`` for the phase that runs eight requests at once). A guard
whose template writes the date also has ``template_date``, the date of the run in ISO format.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class GuardEntry:
    """A guard to measure: Hub repository, pinned revision and the precisions to run."""

    name: str
    repo: str
    revision: str
    precisions: tuple[str, ...]


@dataclass(frozen=True)
class LocalDecisionEntry:
    """A decision model served locally; the GGUF of a precision is ``<prefix><precision>.gguf``."""

    name: str
    repo: str
    revision: str
    precisions: tuple[str, ...]
    prefix: str


@dataclass(frozen=True)
class HostedDecisionEntry:
    """A hosted decision model and its slug on the router."""

    name: str
    slug: str

    @property
    def free(self) -> bool:
        """Free-tier models run a fixed sample inside the daily quota."""
        return self.slug.endswith(":free")


def read_table(path: Path, columns: int) -> list[list[str]]:
    """Rows of a queue file; each row must have at least ``columns`` fields."""
    rows = []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        fields = line.split()
        if len(fields) < columns:
            raise ValueError(f"{path}:{number}: expected {columns} columns, found {len(fields)}")
        rows.append(fields)
    return rows


def load_guards(path: Path) -> list[GuardEntry]:
    return [GuardEntry(r[0], r[1], r[2], tuple(r[3].split(","))) for r in read_table(path, 4)]


def load_local_decision(path: Path) -> list[LocalDecisionEntry]:
    return [LocalDecisionEntry(r[0], r[1], r[2], tuple(r[3].split(",")), r[4]) for r in read_table(path, 5)]


def load_hosted_decision(path: Path) -> list[HostedDecisionEntry]:
    return [HostedDecisionEntry(r[0], r[1]) for r in read_table(path, 2)]


def load_guard_config(config_dir: Path, name: str) -> dict[str, Any]:
    """The config of guard ``name``; raises ``FileNotFoundError`` for an unknown guard."""
    return json.loads((config_dir / "guards" / f"{name}.json").read_text(encoding="utf-8"))
