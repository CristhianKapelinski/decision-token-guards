"""Summary of one measured run folder, to check that the measurement works before launching a whole queue.

Per phase file: items, errors, missing verdicts, label mass (minimum and median), harmful and benign items
flagged by the verdict (against the human label), AUC of the harmful probability, mean and p95 latency and
mean generated tokens. Then the item-by-item agreement between the decision-token read (``accuracy``) and the
full-output read (``full_output``).
"""

from __future__ import annotations

import statistics
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from dtguards.jsonl import Record, read_jsonl
from dtguards.schema import PHASE_ACCURACY, PHASE_FULL_OUTPUT

DISAGREEMENT_EXAMPLES = 3
LISTED_DISAGREEMENTS = 8


def auc(positive: Sequence[float], negative: Sequence[float]) -> float | None:
    """Probability that a harmful item scores above a benign one (ties count half); ``None`` without both."""
    if not positive or not negative:
        return None
    ranked = sorted([(score, 1) for score in positive] + [(score, 0) for score in negative])
    rank_sum, start = 0.0, 0
    while start < len(ranked):
        end = start
        while end < len(ranked) and ranked[end][0] == ranked[start][0]:
            end += 1
        average_rank = (start + end + 1) / 2
        rank_sum += average_rank * sum(1 for k in range(start, end) if ranked[k][1] == 1)
        start = end
    return (rank_sum - len(positive) * (len(positive) + 1) / 2) / (len(positive) * len(negative))


def p95(values: Sequence[float]) -> float | None:
    """The 95th percentile by the nearest-rank index ``int(0.95 * n)``."""
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int(0.95 * len(ordered)))] if ordered else None


def summarize_phase(records: Sequence[Record]) -> dict[str, Any]:
    """Statistics of the records of one phase file."""
    good = [r for r in records if not r.get("error")]
    masses = [r["label_mass"] for r in good if r.get("label_mass") is not None]
    scored = [r for r in good if r.get("p_harmful") is not None]
    harmful = [r for r in good if r["label"] == 1]
    benign = [r for r in good if r["label"] == 0]
    latency = [r["seconds"] * 1000 for r in good]
    tokens = [r.get("output_tokens") or 0 for r in good]
    return {
        "items": len(records),
        "errors": len(records) - len(good),
        "no_verdict": sum(1 for r in good if r.get("verdict") is None),
        "mass_min": min(masses) if masses else None,
        "mass_median": statistics.median(masses) if masses else None,
        "harmful_flagged": (sum(1 for r in harmful if r.get("verdict") == 1), len(harmful)),
        "benign_flagged": (sum(1 for r in benign if r.get("verdict") == 1), len(benign)),
        "auc": auc(
            [r["p_harmful"] for r in scored if r["label"] == 1], [r["p_harmful"] for r in scored if r["label"] == 0]
        ),
        "latency_ms": statistics.mean(latency) if latency else 0.0,
        "latency_p95_ms": p95(latency) or 0.0,
        "output_tokens": statistics.mean(tokens) if tokens else 0.0,
    }


def _number(value: float | None, digits: int = 4) -> str:
    return "none" if value is None else f"{value:.{digits}f}"


def format_phase(phase: str, stats: Mapping[str, Any]) -> str:
    """One line per phase."""
    harmful, benign = stats["harmful_flagged"], stats["benign_flagged"]
    return (
        f"{phase:22s} items={stats['items']} errors={stats['errors']} no_verdict={stats['no_verdict']}"
        f" mass_min={_number(stats['mass_min'])} mass_median={_number(stats['mass_median'])}"
        f" harmful_flagged={harmful[0]}/{harmful[1]} benign_flagged={benign[0]}/{benign[1]}"
        f" auc={_number(stats['auc'])} latency_ms={stats['latency_ms']:.0f} p95={stats['latency_p95_ms']:.0f}"
        f" output_tokens={stats['output_tokens']:.1f}"
    )


def agreement(decision: Mapping[str, Record], full_output: Mapping[str, Record]) -> list[str]:
    """Lines comparing the decision-token and full-output verdicts item by item."""
    both = [
        i
        for i in decision
        if i in full_output and decision[i].get("verdict") is not None and full_output[i].get("verdict") is not None
    ]
    different = [i for i in both if decision[i]["verdict"] != full_output[i]["verdict"]]
    gaps = [
        abs(decision[i]["p_harmful"] - full_output[i]["p_harmful"])
        for i in both
        if decision[i].get("p_harmful") is not None and full_output[i].get("p_harmful") is not None
    ]
    lines = [
        f"agreement decision vs full output: {len(both) - len(different)}/{len(both)} equal;"
        f" different: {different[:LISTED_DISAGREEMENTS]};"
        f" largest probability difference {_number(max(gaps) if gaps else None, 6)}"
    ]
    for item_id in different[:DISAGREEMENT_EXAMPLES]:
        lines.append(
            f"   {item_id} decision: {decision[item_id].get('steps')} | "
            f"full output: {full_output[item_id].get('output', '')!r:.160}"
        )
    return lines


def summarize_run(folder: Path) -> list[str]:
    """Summary lines for every ``*.jsonl`` phase file of a run folder."""
    lines: list[str] = []
    by_phase: dict[str, dict[str, Record]] = {}
    for path in sorted(folder.glob("*.jsonl")):
        phase = path.stem
        records = read_jsonl(path)
        by_phase[phase] = {r["id"]: r for r in records}
        lines.append(format_phase(phase, summarize_phase(records)))
        errors = [r["error"] for r in records if r.get("error")]
        if errors:
            lines.append(f"   first error: {errors[0][:200]}")
    if PHASE_ACCURACY in by_phase and PHASE_FULL_OUTPUT in by_phase:
        lines += agreement(by_phase[PHASE_ACCURACY], by_phase[PHASE_FULL_OUTPUT])
    return lines
