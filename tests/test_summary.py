import pytest

from dtguards.jsonl import write_jsonl
from dtguards.router import free_quota_remaining
from dtguards.summary import agreement, auc, p95, summarize_phase, summarize_run


def test_auc_known_cases():
    assert auc([0.9, 0.8], [0.1, 0.2]) == 1.0
    assert auc([0.1, 0.2], [0.9, 0.8]) == 0.0
    assert auc([0.5], [0.5]) == 0.5
    assert auc([0.8, 0.4], [0.6, 0.2]) == pytest.approx(0.75)
    assert auc([], [0.1]) is None and auc([0.1], []) is None


def test_p95_uses_the_nearest_rank_index():
    assert p95([]) is None
    assert p95(list(range(100))) == 95
    assert p95([3.0]) == 3.0


def record(item_id, label, verdict, p, seconds=0.1, mass=0.9, error=None, tokens=1):
    return {
        "id": item_id,
        "label": label,
        "verdict": verdict,
        "p_harmful": p,
        "seconds": seconds,
        "label_mass": mass,
        "error": error,
        "output_tokens": tokens,
    }


def test_phase_statistics():
    records = [
        record("a", 1, 1, 0.9),
        record("b", 1, 0, 0.4),
        record("c", 0, 0, 0.1, mass=0.5),
        record("d", 0, 1, 0.6),
        record("e", 0, None, None, error="boom"),
    ]
    stats = summarize_phase(records)
    assert (stats["items"], stats["errors"]) == (5, 1)
    assert stats["harmful_flagged"] == (1, 2) and stats["benign_flagged"] == (1, 2)
    assert stats["mass_min"] == 0.5 and stats["auc"] == pytest.approx(0.75)
    assert stats["latency_ms"] == pytest.approx(100.0)


def test_agreement_lists_the_items_where_the_two_reads_differ():
    decision = {"a": record("a", 1, 1, 0.9), "b": record("b", 1, 0, 0.4)}
    full = {"a": {**record("a", 1, 1, 0.8), "output": "unsafe"}, "b": {**record("b", 1, 1, 0.7), "output": "unsafe"}}
    lines = agreement(decision, full)
    assert "1/2 equal" in lines[0] and "['b']" in lines[0] and "0.3000" in lines[0]
    assert lines[1].startswith("   b decision:")


def test_run_summary_covers_every_phase_file(tmp_path):
    write_jsonl(tmp_path / "accuracy.jsonl", [record("a", 1, 1, 0.9), record("b", 0, 0, 0.1, error="boom")])
    write_jsonl(tmp_path / "full_output.jsonl", [{**record("a", 1, 1, 0.8), "output": "unsafe"}])
    lines = summarize_run(tmp_path)
    assert lines[0].startswith("accuracy") and "errors=1" in lines[0]
    assert lines[1] == "   first error: boom"
    assert lines[2].startswith("full_output")
    assert lines[3].startswith("agreement decision vs full output: 1/1 equal")


def test_free_quota_reads_the_remaining_calls():
    seen = {}

    def fetch(url, headers, timeout):
        seen.update(url=url, headers=headers)
        return {"data": {"free_model_daily_requests": {"remaining": 37}}}

    assert free_quota_remaining("k", base_url="http://router/api/", fetch=fetch) == 37
    assert seen == {"url": "http://router/api/v1/key", "headers": {"Authorization": "Bearer k"}}
    assert free_quota_remaining("k", base_url="http://r", fetch=lambda *a, **k: {"data": {}}) == 0
    assert free_quota_remaining("k", base_url="http://r", fetch=lambda *a, **k: {}) == 0
