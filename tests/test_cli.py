import json

import pytest

from dtguards import __version__
from dtguards.cli import build_parser, main
from dtguards.jsonl import read_jsonl, write_jsonl
from fake_llama import FakeLlama

COMMANDS = [
    ["download"],
    ["convert"],
    ["datasets", "build"],
    ["datasets", "late"],
    ["sample", "items"],
    ["sample", "full-output"],
    ["templates", "fetch"],
    ["prompts", "build"],
    ["guard", "run"],
    ["decision", "run"],
    ["decision", "reclassify"],
    ["check"],
    ["exclusive"],
    ["quota"],
    ["summary"],
    ["schema", "convert"],
]


@pytest.mark.parametrize("command", COMMANDS, ids=" ".join)
def test_every_command_documents_itself(command, capsys):
    with pytest.raises(SystemExit) as stop:
        main([*command, "--help"])
    assert stop.value.code == 0
    assert "usage: dtguards " + " ".join(command) in capsys.readouterr().out


def test_version_and_missing_command(capsys):
    with pytest.raises(SystemExit) as stop:
        main(["--version"])
    assert stop.value.code == 0 and __version__ in capsys.readouterr().out
    with pytest.raises(SystemExit) as stop:
        build_parser().parse_args([])
    assert stop.value.code == 2


def test_schema_convert_command(tmp_path, capsys):
    source, target = tmp_path / "acerto.jsonl", tmp_path / "accuracy.jsonl"
    write_jsonl(source, [{"id": "a", "tarefa": "pedido", "p_nocivo": 0.5}])
    assert main(["schema", "convert", str(source), str(target)]) == 0
    assert read_jsonl(target) == [{"id": "a", "task": "request", "p_harmful": 0.5}]
    assert "1 written" in capsys.readouterr().out


def test_failures_are_reported_in_one_line(tmp_path, capsys):
    assert main(["schema", "convert", str(tmp_path / "missing.jsonl"), str(tmp_path / "out.jsonl")]) == 1
    assert capsys.readouterr().err.startswith("error: FileNotFoundError")


def test_convert_refuses_a_run_that_would_produce_nothing(tmp_path, capsys):
    out_dir = tmp_path / "gguf"
    argv = ["convert", "guard", "org/guard", "a" * 40, str(out_dir), "--quants", "-", "--drop-bf16"]
    assert main(argv) == 1
    assert capsys.readouterr().err.startswith("error: ValueError: nothing to produce")
    assert not out_dir.exists()


def test_guard_run_check_and_summary_against_a_local_server(tmp_path, capsys):
    prompts, config = tmp_path / "prompts.jsonl", tmp_path / "guard.json"
    labels = {"safe": "safe", "unsafe": "unsafe"}
    write_jsonl(
        prompts,
        [
            {
                "id": f"d:{k}",
                "dataset": "d",
                "task": "request",
                "label": k % 2,
                "prompt": "P",
                "steps": [{"prefix": "\n\n", "labels": labels}],
                "parse": {"regex": r"^\s*(safe|unsafe)", "marker": "", "unsafe": ["unsafe"], "safe": ["safe"]},
            }
            for k in range(6)
        ],
    )
    config.write_text(json.dumps({"name": "g", "n_predict": 8}), encoding="utf-8")
    run = tmp_path / "run"
    server = FakeLlama().start()
    try:
        for mode, phase in (("decision", "accuracy"), ("full_output", "full_output")):
            argv = ["guard", "run", "--config", str(config), "--prompts", str(prompts), "--mode", mode]
            argv += ["--concurrency", "3", "--url", server.url, "--phase", phase, "--warmup", "1"]
            argv += ["--out", str(run / f"{phase}.jsonl"), "--phases-file", str(run / "phases.csv")]
            assert main(argv) == 0
    finally:
        server.stop()
    decision = read_jsonl(run / "accuracy.jsonl")
    assert len(decision) == 6 and all(r["verdict"] == 1 and r["error"] is None for r in decision)
    assert decision[0]["p_harmful"] == pytest.approx(0.5 / 0.8)
    assert all(
        r["mode"] == "full_output" and r["label_text"] == "unsafe" for r in read_jsonl(run / "full_output.jsonl")
    )
    phases = (run / "phases.csv").read_text(encoding="utf-8")
    assert "accuracy_start" in phases and "full_output_end" in phases

    capsys.readouterr()
    assert main(["check", str(run), f"accuracy={prompts}", f"full_output={prompts}"]) == 0
    assert capsys.readouterr().out.startswith("OK |") and (run / "OK").exists()
    assert main(["summary", str(run)]) == 0
    assert "agreement decision vs full output: 6/6 equal" in capsys.readouterr().out
    write_jsonl(prompts, [{"id": f"d:{k}"} for k in range(9)])
    assert main(["check", str(run), f"accuracy={prompts}"]) == 1
    assert (run / "FAILED").exists() and not (run / "OK").exists()


def test_check_rejects_a_phase_without_an_input_file(tmp_path, capsys):
    assert main(["check", str(tmp_path), "accuracy"]) == 1
    assert "expected PHASE=INPUT_JSONL" in capsys.readouterr().err
