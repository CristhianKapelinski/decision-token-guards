from dtguards.check import check_run, write_marker
from dtguards.jsonl import write_jsonl


def inputs(tmp_path, count=4):
    path = tmp_path / "items.jsonl"
    write_jsonl(path, [{"id": f"d:{k}"} for k in range(count)])
    return path


def records(count=4, mass=0.9, mode="decision", errors=0):
    return [
        {
            "id": f"d:{k}",
            "mode": mode,
            "label_mass": mass,
            "error": "boom" if k < errors else None,
        }
        for k in range(count)
    ]


def run_folder(tmp_path):
    folder = tmp_path / "run"
    folder.mkdir()
    return folder


def test_complete_run_passes_and_marker_lists_the_counts(tmp_path):
    folder, items = run_folder(tmp_path), inputs(tmp_path)
    write_jsonl(folder / "accuracy.jsonl", records())
    result = check_run(folder, {"accuracy": items})
    assert result.ok
    marker = write_marker(folder, result)
    assert marker.name == "OK"
    assert "accuracy: 4 records of 4, missing 0, repeated 0, errors 0, median label mass 0.9000" in marker.read_text()


def test_missing_and_repeated_items_fail(tmp_path):
    folder, items = run_folder(tmp_path), inputs(tmp_path)
    write_jsonl(folder / "accuracy.jsonl", [*records(3), {"id": "d:0", "mode": "decision", "label_mass": 0.9}])
    result = check_run(folder, {"accuracy": items})
    assert not result.ok
    assert "accuracy: 1 of 4 items missing" in result.problems
    assert "accuracy: 1 repeated ids" in result.problems


def test_missing_output_file_fails(tmp_path):
    folder, items = run_folder(tmp_path), inputs(tmp_path)
    assert check_run(folder, {"accuracy": items}).problems == ["accuracy: output file missing"]


def test_error_rate_boundary_is_two_percent(tmp_path):
    folder, items = run_folder(tmp_path), inputs(tmp_path, 100)
    write_jsonl(folder / "accuracy.jsonl", records(100, errors=2))
    assert check_run(folder, {"accuracy": items}).ok
    write_jsonl(folder / "accuracy.jsonl", records(100, errors=3))
    result = check_run(folder, {"accuracy": items})
    assert not result.ok and "3 of 100 with an error (e.g. boom)" in result.problems[0]


def test_low_label_mass_fails_only_for_decision_token_reads(tmp_path):
    folder, items = run_folder(tmp_path), inputs(tmp_path)
    write_jsonl(folder / "accuracy.jsonl", records(mass=0.3))
    result = check_run(folder, {"accuracy": items})
    assert result.problems == ["accuracy: median label mass 0.3000 < 0.5"]
    write_jsonl(folder / "full_output.jsonl", records(mass=0.1, mode="full_output"))
    assert check_run(folder, {"full_output": items}).ok


def test_more_than_two_percent_of_items_with_low_label_mass_fails(tmp_path):
    folder, items = run_folder(tmp_path), inputs(tmp_path, 100)
    rows = records(100)
    for row in rows[:2]:
        row["label_mass"] = 0.1
    write_jsonl(folder / "accuracy.jsonl", rows)
    assert check_run(folder, {"accuracy": items}).ok
    rows[2]["label_mass"] = 0.1
    write_jsonl(folder / "accuracy.jsonl", rows)
    assert check_run(folder, {"accuracy": items}).problems == ["accuracy: 3 of 100 items with label mass below 0.5"]
    assert check_run(folder, {"accuracy": items}, max_low_mass_rate=0.05).ok


def low_mass_rows(count, low):
    rows = records(count)
    for row in rows[:low]:
        row["label_mass"] = 0.1
    return rows


def test_justification_raises_the_low_mass_limit_up_to_its_ceiling(tmp_path):
    folder, items = run_folder(tmp_path), inputs(tmp_path, 100)
    write_jsonl(folder / "accuracy.jsonl", low_mass_rows(100, 3))
    assert not check_run(folder, {"accuracy": items}).ok
    (folder / "LOW_MASS_JUSTIFIED").write_text("the guard answers some requests instead of judging them\n")
    result = check_run(folder, {"accuracy": items})
    assert result.ok
    marker = write_marker(folder, result).read_text()
    assert "accepted up to 5% of the items by the justification: the guard answers some requests" in marker
    write_jsonl(folder / "accuracy.jsonl", low_mass_rows(100, 8))
    assert check_run(folder, {"accuracy": items}).problems == [
        "accuracy: 8 of 100 items with label mass below 0.5 (above the ceiling even with the justification)"
    ]


def test_justification_in_a_parent_folder_covers_its_formats_and_extra_items(tmp_path):
    items = inputs(tmp_path, 100)
    extra = tmp_path / "model" / "Q8_0" / "extra"
    extra.mkdir(parents=True)
    write_jsonl(extra / "accuracy.jsonl", low_mass_rows(100, 3))
    assert not check_run(extra, {"accuracy": items}).ok
    (tmp_path / "model" / "LOW_MASS_JUSTIFIED").write_text("checked by hand\n")
    assert check_run(extra, {"accuracy": items}).ok


def test_thresholds_are_parameters(tmp_path):
    folder, items = run_folder(tmp_path), inputs(tmp_path)
    write_jsonl(folder / "accuracy.jsonl", records(mass=0.3))
    assert check_run(folder, {"accuracy": items}, min_label_mass=0.2).ok


def test_marker_replaces_the_previous_one(tmp_path):
    folder, items = run_folder(tmp_path), inputs(tmp_path)
    bad = check_run(folder, {"accuracy": items})
    assert write_marker(folder, bad).name == "FAILED"
    write_jsonl(folder / "accuracy.jsonl", records())
    good = check_run(folder, {"accuracy": items})
    assert write_marker(folder, good).name == "OK"
    assert sorted(p.name for p in folder.iterdir() if p.name in ("OK", "FAILED")) == ["OK"]
    assert write_marker(folder, bad).name == "FAILED"
    assert sorted(p.name for p in folder.iterdir() if p.name in ("OK", "FAILED")) == ["FAILED"]
