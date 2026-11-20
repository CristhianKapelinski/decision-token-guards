import threading

import pytest

from dtguards.jsonl import read_jsonl, write_jsonl
from dtguards.runner import AbortRun, resume, run_phase


def make_items(count):
    return [{"id": f"d:{k}", "dataset": "d", "task": "request", "label": k % 2} for k in range(count)]


def test_resume_drops_records_with_an_error_and_keeps_the_rest(tmp_path):
    path = tmp_path / "accuracy.jsonl"
    write_jsonl(
        path,
        [
            {"id": "d:0", "error": None, "verdict": 1},
            {"id": "d:1", "error": "ConnectionError: server down"},
            {"id": "d:2", "verdict": 0},
        ],
    )
    assert resume(path) == {"d:0", "d:2"}
    assert [r["id"] for r in read_jsonl(path)] == ["d:0", "d:2"]
    assert resume(tmp_path / "missing.jsonl") == set()


def test_run_redoes_errored_items_and_skips_finished_ones(tmp_path):
    out = tmp_path / "accuracy.jsonl"
    write_jsonl(
        out,
        [
            {"id": "d:0", "error": None, "verdict": 1},
            {"id": "d:1", "error": "Timeout"},
        ],
    )
    calls = []

    def judge(item):
        calls.append(item["id"])
        return {"verdict": 1, "p_harmful": 0.9}

    written = run_phase(make_items(4), judge, out, mode="decision", concurrency=2, phase="accuracy", warmup=0)
    assert written == 3
    assert sorted(calls) == ["d:1", "d:2", "d:3"]
    records = read_jsonl(out)
    assert sorted(r["id"] for r in records) == ["d:0", "d:1", "d:2", "d:3"]
    assert all(r["error"] is None for r in records)


def test_a_failing_item_becomes_an_error_record_and_the_run_continues(tmp_path):
    out = tmp_path / "accuracy.jsonl"

    def judge(item):
        if item["id"] == "d:1":
            raise RuntimeError("boom")
        return {"verdict": 0}

    run_phase(make_items(3), judge, out, mode="decision", concurrency=3, phase="accuracy", warmup=0)
    by_id = {r["id"]: r for r in read_jsonl(out)}
    assert by_id["d:1"]["error"] == "RuntimeError: boom"
    assert by_id["d:0"]["error"] is None
    # the errored item is picked up again by the next run
    run_phase(
        make_items(3), lambda item: {"verdict": 1}, out, mode="decision", concurrency=1, phase="accuracy", warmup=0
    )
    assert {r["id"]: r["error"] for r in read_jsonl(out)} == {"d:0": None, "d:1": None, "d:2": None}


def test_records_carry_the_run_fields_and_phase_markers_are_written(tmp_path):
    out, phases = tmp_path / "out.jsonl", tmp_path / "phases.csv"
    run_phase(
        make_items(1),
        lambda item: {"verdict": 1},
        out,
        mode="full_output",
        concurrency=4,
        phase="full_output",
        phases_file=phases,
        warmup=0,
        extra_fields={"cache": True},
    )
    record = read_jsonl(out)[0]
    assert record["mode"] == "full_output"
    assert record["cache"] is True
    assert record["concurrency"] == 4
    assert record["task"] == "request"
    assert record["seconds"] >= 0
    names = [line.split(",")[0] for line in phases.read_text(encoding="utf-8").splitlines()]
    assert names == ["full_output_start", "full_output_end"]


def test_warmup_is_not_recorded_and_its_failures_do_not_stop_the_run(tmp_path):
    out = tmp_path / "out.jsonl"
    seen = []
    lock = threading.Lock()

    def judge(item):
        with lock:
            seen.append(item["id"])
            first_call = len(seen) <= 2
        if first_call:
            raise RuntimeError("cold server")
        return {"verdict": 0}

    run_phase(make_items(5), judge, out, mode="decision", concurrency=1, phase="accuracy", warmup=2)
    assert len(read_jsonl(out)) == 5
    assert len(seen) == 7


def test_an_abort_in_the_warmup_stops_the_phase_before_any_record(tmp_path):
    out = tmp_path / "out.jsonl"

    def judge(item):
        raise AbortRun("the server applied another sampling")

    with pytest.raises(AbortRun):
        run_phase(make_items(3), judge, out, mode="decision", concurrency=2, phase="accuracy", warmup=1)
    assert not out.exists()
