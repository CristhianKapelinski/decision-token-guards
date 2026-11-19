from dtguards.jsonl import read_jsonl, write_jsonl


def test_round_trip_keeps_unicode_and_leaves_no_temporary_file(tmp_path):
    path = tmp_path / "nested" / "records.jsonl"
    records = [{"id": "a", "text": "Ωmega"}, {"id": "b", "text": "plain"}]
    assert write_jsonl(path, records) == 2
    assert read_jsonl(path) == records
    assert "Ωmega" in path.read_text(encoding="utf-8")
    assert not path.with_name("records.jsonl.tmp").exists()


def test_blank_lines_are_ignored(tmp_path):
    path = tmp_path / "records.jsonl"
    path.write_text('{"id": 1}\n\n{"id": 2}\n', encoding="utf-8")
    assert [r["id"] for r in read_jsonl(path)] == [1, 2]
