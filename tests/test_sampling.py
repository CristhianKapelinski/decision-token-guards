import hashlib
import random

from dtguards.jsonl import read_jsonl, write_jsonl
from dtguards.sampling import resample_full_output, sample_items, sample_key, write_sample


def make_items(per_dataset=30, datasets=("alpha", "beta")):
    return [
        {"id": f"{name}:{k}", "dataset": name, "task": "request", "label": k % 2}
        for name in datasets
        for k in range(per_dataset)
    ]


def test_key_is_the_sha1_of_the_id():
    assert sample_key("alpha:1") == hashlib.sha1(b"alpha:1").hexdigest()


def test_sample_takes_the_n_smallest_hashes_of_each_dataset():
    items = make_items()
    sample = sample_items(items, 7)
    assert len(sample) == 14
    for name in ("alpha", "beta"):
        expected = sorted((i["id"] for i in items if i["dataset"] == name), key=sample_key)[:7]
        assert {i["id"] for i in sample if i["dataset"] == name} == set(expected)


def test_sample_does_not_depend_on_the_order_of_the_file():
    items = make_items()
    shuffled = items[:]
    random.Random(3).shuffle(shuffled)
    assert {i["id"] for i in sample_items(items, 9)} == {i["id"] for i in sample_items(shuffled, 9)}
    assert [i["id"] for i in sample_items(shuffled, 9)] == [
        i["id"] for i in shuffled if i["id"] in {j["id"] for j in sample_items(items, 9)}
    ]


def test_small_datasets_are_kept_whole_and_n_larger_than_the_set_is_harmless():
    items = make_items(per_dataset=3)
    assert sample_items(items, 100) == items
    assert sample_items([], 5) == []


def test_sample_is_a_prefix_of_a_larger_sample():
    items = make_items()
    small = {i["id"] for i in sample_items(items, 5)}
    large = {i["id"] for i in sample_items(items, 10)}
    assert small < large


def test_write_sample_round_trip(tmp_path):
    write_jsonl(tmp_path / "items.jsonl", make_items())
    assert write_sample(tmp_path / "items.jsonl", 4, tmp_path / "sample.jsonl") == 8
    assert len(read_jsonl(tmp_path / "sample.jsonl")) == 8


def test_resampling_the_full_output_leaves_reasoning_guards_alone(tmp_path):
    items = make_items()
    write_jsonl(tmp_path / "plain.jsonl", items)
    write_jsonl(tmp_path / "plain-cost.jsonl", items[:2])
    write_jsonl(tmp_path / "plain-full_output.jsonl", items[:1])  # stale sample
    reasoning = [{**item, "full_output_prompt": "long"} for item in items]
    write_jsonl(tmp_path / "thinker.jsonl", items)  # decision prompts carry no reasoning key
    write_jsonl(tmp_path / "thinker-full_output.jsonl", reasoning[:5])
    write_jsonl(tmp_path / "thinker-cost.jsonl", reasoning[:2])
    write_jsonl(tmp_path / "pending.jsonl", items)
    write_jsonl(tmp_path / "pending-cost.jsonl", reasoning[:2])

    status = resample_full_output(tmp_path, 6)

    assert set(status) == {"plain", "thinker", "pending"}
    assert len(read_jsonl(tmp_path / "plain-full_output.jsonl")) == 12
    assert len(read_jsonl(tmp_path / "thinker-full_output.jsonl")) == 5
    assert not (tmp_path / "pending-full_output.jsonl").exists()
    assert status["thinker"].startswith("kept")
    assert status["pending"].startswith("skipped")
    before = (tmp_path / "plain-full_output.jsonl").read_bytes()
    resample_full_output(tmp_path, 6, ["plain"])
    assert (tmp_path / "plain-full_output.jsonl").read_bytes() == before
