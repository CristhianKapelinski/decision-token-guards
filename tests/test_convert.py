import hashlib
import json
import subprocess
from pathlib import Path

import pytest

from dtguards.config import Settings
from dtguards.convert import convert_model


class FakeTools:
    """Stands in for the llama.cpp converter and quantizer: writes deterministic files."""

    def __init__(self):
        self.commands = []

    def downloader(self, repo, revision, dest, **kwargs):
        dest.mkdir(parents=True)
        (dest / "model.safetensors").write_bytes(b"weights")
        self.downloaded = (repo, revision)

    def run(self, command, check, stdout=None):
        self.commands.append(command)
        if "--outfile" in command:
            target = command[command.index("--outfile") + 1]
            payload = b"bf16-gguf"
        else:
            target = command[2]
            payload = f"{command[3]}-gguf".encode()
        Path(target).write_bytes(payload)


def test_conversion_records_digests_and_removes_the_checkpoint(tmp_path):
    tools = FakeTools()
    settings = Settings.from_env({"DTG_CONVERT_SCRIPT": "/tool/convert.py", "DTG_QUANTIZE_BIN": "/tool/quantize"})
    record = convert_model(
        "guard-a",
        "org/guard",
        "b" * 40,
        tmp_path,
        ["Q8_0", "Q4_K_M"],
        settings=settings,
        downloader=tools.downloader,
        run=tools.run,
    )
    assert tools.downloaded == ("org/guard", "b" * 40)
    convert_command, quant_a, quant_b = tools.commands
    assert convert_command[1:3] == ["/tool/convert.py", str(tmp_path / "hf-guard-a")]
    assert convert_command[3:5] == ["--outtype", "bf16"]
    assert quant_a[0] == "/tool/quantize" and quant_a[3] == "Q8_0"
    assert quant_b[3] == "Q4_K_M"
    assert set(record["files"]) == {"Q8_0", "Q4_K_M", "BF16"}
    assert record["files"]["Q8_0"] == {
        "file": "guard-a-Q8_0.gguf",
        "bytes": len(b"Q8_0-gguf"),
        "sha256": hashlib.sha256(b"Q8_0-gguf").hexdigest(),
    }
    assert not (tmp_path / "hf-guard-a").exists()
    assert json.loads((tmp_path / "guard-a.json").read_text(encoding="utf-8")) == record
    assert (tmp_path / "guard-a-BF16.gguf").exists()


def test_dropping_bf16_deletes_the_file_and_leaves_it_out_of_the_record(tmp_path):
    tools = FakeTools()
    record = convert_model(
        "guard-b",
        "org/guard",
        "c" * 40,
        tmp_path,
        keep_bf16=False,
        settings=Settings.from_env({}),
        downloader=tools.downloader,
        run=tools.run,
    )
    assert set(record["files"]) == {"Q8_0", "Q4_K_M"}
    assert not (tmp_path / "guard-b-BF16.gguf").exists()
    assert (tmp_path / "guard-b-Q8_0.gguf").exists()


def test_a_failing_tool_keeps_the_checkpoint_so_a_retry_can_reuse_it(tmp_path):
    tools = FakeTools()

    def failing_run(command, check, stdout=None):
        raise subprocess.CalledProcessError(1, command)

    with pytest.raises(subprocess.CalledProcessError):
        convert_model(
            "guard-c",
            "org/guard",
            "d" * 40,
            tmp_path,
            settings=Settings.from_env({}),
            downloader=tools.downloader,
            run=failing_run,
        )
    assert (tmp_path / "hf-guard-c" / "model.safetensors").exists()
    assert not (tmp_path / "guard-c.json").exists()
