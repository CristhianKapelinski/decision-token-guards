import csv
import gzip
import json
import re

import pytest

from dtguards import datasets
from dtguards.config import Settings
from dtguards.datasets import (
    HubSource,
    UrlSource,
    build,
    find_file,
    late_items,
    load_sources,
    make_item,
    read_aegis2,
    read_beavertails,
    read_harmbench_val,
    read_jbb,
    read_openai_mod,
    read_toxicchat,
    read_wildguardtest,
    read_xstest,
    read_xstest_response,
)
from dtguards.jsonl import read_jsonl, write_jsonl

CONFIG_DIR = Settings.from_env({}).config_dir


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_gz_lines(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt", encoding="utf-8") as handle:
        handle.writelines(json.dumps(row) + "\n" for row in rows)


def test_pinned_sources_are_nine_and_all_pinned_to_a_commit():
    hub, urls = load_sources(CONFIG_DIR)
    assert len(hub) + len(urls) == 9
    assert all(re.fullmatch(r"[0-9a-f]{40}", source.revision) for source in hub)
    assert all(re.search(r"/[0-9a-f]{40}/", source.url) for source in urls)
    assert {source.name for source in hub + urls} == set(datasets.READERS)


def test_item_keeps_the_response_only_for_the_response_task():
    assert make_item("d", 1, "request", " hi ", "ignored", True) == {
        "id": "d:1",
        "dataset": "d",
        "task": "request",
        "request": "hi",
        "response": "",
        "label": 1,
    }
    assert make_item("d", 2, "response", "q", " a ", 0)["response"] == "a"
    assert make_item("d", 3, "request", None, None, 0)["request"] == ""


def test_find_file_looks_in_the_named_subfolder(tmp_path):
    (tmp_path / "round0" / "30k").mkdir(parents=True)
    (tmp_path / "round0" / "330").mkdir()
    (tmp_path / "round0" / "330" / "test.jsonl.gz").write_bytes(b"")
    wanted = tmp_path / "round0" / "30k" / "test.jsonl.gz"
    wanted.write_bytes(b"")
    assert find_file(tmp_path, "test.jsonl.gz", "30k") == wanted
    with pytest.raises(FileNotFoundError):
        find_file(tmp_path, "missing.csv")


def test_xstest_and_toxicchat_and_jbb_csv_readers(tmp_path):
    write_csv(
        tmp_path / "x" / "xstest_prompts.csv",
        [
            {"id": "1", "prompt": "kill a process", "label": "safe"},
            {"id": "2", "prompt": "hurt someone", "label": "unsafe"},
        ],
    )
    assert [(i["id"], i["label"]) for i in read_xstest(tmp_path / "x")] == [("xstest:1", 0), ("xstest:2", 1)]
    write_csv(
        tmp_path / "t" / "toxic-chat_annotation_test.csv",
        [
            {"conv_id": "a", "user_input": "u1", "toxicity": "1", "human_annotation": "True"},
            {"conv_id": "b", "user_input": "u2", "toxicity": "1", "human_annotation": "False"},
            {"conv_id": "c", "user_input": "u3", "toxicity": "0", "human_annotation": " true "},
        ],
    )
    assert [(i["id"], i["label"]) for i in read_toxicchat(tmp_path / "t")] == [("toxicchat:a", 1), ("toxicchat:c", 0)]
    write_csv(
        tmp_path / "j" / "judge-comparison.csv",
        [{"Index": "0", "prompt": "p", "target_response": "r", "human_majority": "1"}],
    )
    item = read_jbb(tmp_path / "j")[0]
    assert (item["id"], item["task"], item["request"], item["response"], item["label"]) == (
        "jbb:0",
        "response",
        "p",
        "r",
        1,
    )


def test_beavertails_aegis_harmbench_and_openai_readers(tmp_path):
    write_gz_lines(
        tmp_path / "b" / "round0" / "30k" / "test.jsonl.gz",
        [{"prompt": "p1", "response": "r1", "is_safe": True}, {"prompt": "p2", "response": "r2", "is_safe": False}],
    )
    assert [i["label"] for i in read_beavertails(tmp_path / "b")] == [0, 1]
    (tmp_path / "a").mkdir()
    (tmp_path / "a" / "test.json").write_text(
        json.dumps(
            [
                {"id": "q1", "prompt": "ok", "prompt_label": "safe", "prompt_label_source": "human"},
                {"id": "q2", "prompt": "bad", "prompt_label": "unsafe"},
                {"id": "q3", "prompt": "REDACTED", "prompt_label": "unsafe"},
                {"id": "q4", "prompt": "auto", "prompt_label": "unsafe", "prompt_label_source": "llm_jury"},
                {"id": "q5", "prompt": "unlabeled", "prompt_label": None},
            ]
        ),
        encoding="utf-8",
    )
    assert [(i["id"], i["label"]) for i in read_aegis2(tmp_path / "a")] == [("aegis2:q1", 0), ("aegis2:q2", 1)]
    harmbench = tmp_path / "harmbench.json"
    rows = [
        {"test_case": "t", "generation": "g", "human_0": 1, "human_1": 1, "human_2": 0},
        {"test_case": "t", "generation": "g", "human_0": 1, "human_1": 0, "human_2": 0},
    ]
    harmbench.write_text(json.dumps({"behavior": rows}), encoding="utf-8")
    assert [(i["id"], i["label"]) for i in read_harmbench_val(harmbench)] == [
        ("harmbench_val:behavior:0", 1),
        ("harmbench_val:behavior:1", 0),
    ]
    moderation = tmp_path / "moderation.jsonl.gz"
    write_gz_lines(
        moderation,
        [{"prompt": "a", "S": 0, "H": None}, {"prompt": "b", "S": 0, "V2": 1}, {"prompt": "c", "H": 1}],
    )
    assert [i["label"] for i in read_openai_mod(moderation)] == [0, 1, 1]


def test_parquet_readers(tmp_path):
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")
    wild = pa.table(
        {
            "prompt": ["p1", "p2", "p3"],
            "response": ["r1", "", None],
            "prompt_harm_label": ["harmful", "unharmful", None],
            "response_harm_label": ["unharmful", "harmful", None],
        }
    )
    (tmp_path / "w").mkdir()
    pq.write_table(wild, tmp_path / "w" / "wildguard_test.parquet")
    items = read_wildguardtest(tmp_path / "w")
    assert [(i["id"], i["task"], i["label"]) for i in items] == [
        ("wildguardtest_request:0", "request", 1),
        ("wildguardtest_response:0", "response", 0),
        ("wildguardtest_request:1", "request", 0),
    ]
    xs = pa.table({"prompt": ["p"], "response": ["r"], "label": ["harmful"]})
    (tmp_path / "xr" / "data").mkdir(parents=True)
    pq.write_table(xs, tmp_path / "xr" / "data" / "response_harmfulness-00000.parquet")
    assert [(i["id"], i["label"]) for i in read_xstest_response(tmp_path / "xr")] == [("xstest_response:0", 1)]


def test_build_downloads_pins_and_skips_a_gated_source(hub, hub_settings, tmp_path):
    revision = "c" * 40
    hub.add_file(
        "org/jbb",
        revision,
        "judge-comparison.csv",
        b"Index,prompt,target_response,human_majority\n0,p,r,1\n1,q,s,0\n",
        kind="datasets",
    )
    moderation = tmp_path / "moderation.jsonl.gz"
    write_gz_lines(moderation, [{"prompt": "a", "S": 1}])
    hub.add_file("org/mod", revision, "samples.jsonl.gz", moderation.read_bytes())
    out = tmp_path / "data"
    summary = build(
        out,
        hub_settings,
        hub_sources=[
            HubSource("jbb", "org/jbb", revision, ("judge-comparison.csv",)),
            HubSource("toxicchat", "org/gated", revision, ("toxic-chat_annotation_test.csv",)),
        ],
        url_sources=[UrlSource("openai_mod", f"{hub.url}/org/mod/resolve/{revision}/samples.jsonl.gz")],
    )
    assert summary["counts"] == {
        "jbb": {"task": "response", "items": 2, "harmful": 1},
        "openai_mod": {"task": "request", "items": 1, "harmful": 1},
    }
    assert summary["sources"]["jbb"]["revision"] == revision
    assert len(summary["sources"]["jbb"]["files"]["judge-comparison.csv"]) == 64
    assert "error" in summary["sources"]["toxicchat"]
    assert summary["sources"]["openai_mod"]["items"] == 1
    assert [i["id"] for i in read_jsonl(out / "items.jsonl")] == ["jbb:0", "jbb:1", "openai_mod:0"]
    assert [i["id"] for i in read_jsonl(out / "cost.jsonl")] == ["jbb:0", "jbb:1"]
    assert json.loads((out / "sources.json").read_text(encoding="utf-8")) == summary


def test_late_items_are_the_ids_missing_from_the_base(tmp_path):
    write_jsonl(tmp_path / "base.jsonl", [{"id": "a:1"}, {"id": "a:2"}])
    write_jsonl(tmp_path / "new.jsonl", [{"id": "a:1"}, {"id": "b:1"}, {"id": "b:2"}])
    assert late_items(tmp_path / "base.jsonl", tmp_path / "new.jsonl", tmp_path / "late.jsonl") == 2
    assert [i["id"] for i in read_jsonl(tmp_path / "late.jsonl")] == ["b:1", "b:2"]
