"""Check a measured run before it counts as done.

For every expected phase: exactly one record per input id (none missing, none repeated), at most
``max_error_rate`` of the records with an error, and, for decision-token reads, a median label mass of at
least ``min_label_mass`` with at most ``max_low_mass_rate`` of the items below it (a low mass means the prompt
is wrong or a label is not recognized, and the score is not valid; the median alone misses a label that only
some items receive). The low-mass limit rises to ``max_low_mass_rate_justified`` only when the run folder, or
one of the two folders above it, holds a ``LOW_MASS_JUSTIFIED`` file written after inspecting the items: the
mass is low because the guard itself writes no verdict on them (for example, it answers some requests instead
of judging them), not because the read misses a label. The file's text is copied into the ``OK`` marker, and
the ceiling still rejects a misread label that reaches more items.
The result is written into the run folder as ``OK`` (with the counts) or ``FAILED`` (with the reasons); one
removes the other, and the command exits non-zero on failure.
"""

from __future__ import annotations

import statistics
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path

from dtguards.jsonl import read_jsonl
from dtguards.schema import MODE_DECISION

MARKER_OK = "OK"
MARKER_FAILED = "FAILED"
JUSTIFICATION_FILE = "LOW_MASS_JUSTIFIED"
JUSTIFICATION_DEPTH = 3
EXAMPLE_LIMIT = 160


@dataclass
class CheckResult:
    """Outcome of checking one run folder."""

    problems: list[str] = field(default_factory=list)
    lines: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.problems

    def summary(self) -> str:
        return f"{MARKER_OK if self.ok else MARKER_FAILED} | " + "; ".join(self.problems or self.lines)


def find_justification(folder: Path) -> str | None:
    """Text of the low-mass justification in ``folder`` or one of the two folders above it, if any."""
    current = folder
    for _ in range(JUSTIFICATION_DEPTH):
        path = current / JUSTIFICATION_FILE
        if path.exists():
            return path.read_text(encoding="utf-8").strip() or "(empty file)"
        current = current.parent
    return None


def check_run(
    folder: Path,
    phases: Mapping[str, Path],
    *,
    max_error_rate: float = 0.02,
    min_label_mass: float = 0.5,
    max_low_mass_rate: float = 0.02,
    max_low_mass_rate_justified: float = 0.05,
) -> CheckResult:
    """Check ``folder/<phase>.jsonl`` against the input file of each phase in ``phases``."""
    result = CheckResult()
    justification = find_justification(folder)
    low_mass_limit = max_low_mass_rate_justified if justification else max_low_mass_rate
    for phase, input_path in phases.items():
        output = folder / f"{phase}.jsonl"
        if not output.exists():
            result.problems.append(f"{phase}: output file missing")
            continue
        expected = {record["id"] for record in read_jsonl(input_path)}
        records = read_jsonl(output)
        seen = [record["id"] for record in records]
        missing = len(expected - set(seen))
        repeated = len(seen) - len(set(seen))
        errors = sum(1 for record in records if record.get("error"))
        masses = [
            record["label_mass"]
            for record in records
            if not record.get("error") and record.get("label_mass") is not None and record.get("mode") == MODE_DECISION
        ]
        mass = statistics.median(masses) if masses else None
        low = sum(1 for value in masses if value < min_label_mass)
        counts = f"{len(records)} records of {len(expected)}, missing {missing}, repeated {repeated}, errors {errors}"
        result.lines.append(
            f"{phase}: {counts}"
            + (f", median label mass {mass:.4f}, below {min_label_mass} in {low}" if mass is not None else "")
        )
        if missing:
            result.problems.append(f"{phase}: {missing} of {len(expected)} items missing")
        if repeated:
            result.problems.append(f"{phase}: {repeated} repeated ids")
        if records and errors / len(records) > max_error_rate:
            example = next(record["error"] for record in records if record.get("error"))
            result.problems.append(
                f"{phase}: {errors} of {len(records)} with an error (e.g. {example[:EXAMPLE_LIMIT]})"
            )
        if mass is not None and mass < min_label_mass:
            result.problems.append(f"{phase}: median label mass {mass:.4f} < {min_label_mass}")
        elif masses and low / len(masses) > low_mass_limit:
            result.problems.append(
                f"{phase}: {low} of {len(masses)} items with label mass below {min_label_mass}"
                + (" (above the ceiling even with the justification)" if justification else "")
            )
    if justification:
        result.lines.append(
            f"low label mass accepted up to {max_low_mass_rate_justified:.0%} of the items by the justification: "
            + justification
        )
    return result


def write_marker(folder: Path, result: CheckResult) -> Path:
    """Write ``OK`` or ``FAILED`` (removing the other) and return the file written."""
    for name in (MARKER_OK, MARKER_FAILED):
        (folder / name).unlink(missing_ok=True)
    target = folder / (MARKER_OK if result.ok else MARKER_FAILED)
    target.write_text("\n".join(result.problems + result.lines) + "\n", encoding="utf-8")
    return target
