import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from dtguards.config import Settings
from dtguards.convert import ConvertedWeightsError, convert_model, parse_quants
from dtguards.gguf_values import BadValue
from gguf_files import write_gguf


class FakeTools:
    """Stands in for the llama.cpp converter and quantizer: writes deterministic files.

    ``checks`` lists what the read-back reports after each conversion (default: clean every time).
    """

    def __init__(self, checks=()):
        self.commands = []
        self.checks = list(checks)
        self.checked = []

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
            target = command[-2]
            payload = f"{command[-1]}-gguf".encode()
        Path(target).write_bytes(payload)

    def read_back(self, path):
        self.checked.append(path)
        return self.checks.pop(0) if self.checks else []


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
        read_back=tools.read_back,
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
    assert tools.checked == [tmp_path / "guard-a-BF16.gguf"]


def test_converter_and_quantizer_can_be_wrapper_commands_with_arguments(tmp_path):
    tools = FakeTools()
    settings = Settings.from_env(
        {
            "DTG_CONVERT_PYTHON": "/opt/wrap/python.sh -u",
            "DTG_CONVERT_SCRIPT": "/tool/convert.py",
            "DTG_QUANTIZE_BIN": "'/opt/with space/quantize.sh' --threads 2",
        }
    )
    convert_model(
        "guard-j",
        "org/guard",
        "5" * 40,
        tmp_path,
        ["Q8_0"],
        settings=settings,
        downloader=tools.downloader,
        run=tools.run,
        read_back=tools.read_back,
    )
    convert_command, quantize_command = tools.commands
    assert convert_command[:3] == ["/opt/wrap/python.sh", "-u", "/tool/convert.py"]
    assert quantize_command[:3] == ["/opt/with space/quantize.sh", "--threads", "2"]


def test_the_running_interpreter_converts_when_none_is_configured(tmp_path):
    tools = FakeTools()
    convert_model(
        "guard-k",
        "org/guard",
        "6" * 40,
        tmp_path,
        (),
        settings=Settings.from_env({}),
        downloader=tools.downloader,
        run=tools.run,
        read_back=tools.read_back,
    )
    assert tools.commands[0][0] == sys.executable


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
        read_back=tools.read_back,
    )
    assert set(record["files"]) == {"Q8_0", "Q4_K_M"}
    assert not (tmp_path / "guard-b-BF16.gguf").exists()
    assert (tmp_path / "guard-b-Q8_0.gguf").exists()


def test_without_quantization_types_only_the_bf16_file_is_made_and_recorded(tmp_path):
    tools = FakeTools()
    record = convert_model(
        "guard-h",
        "org/guard",
        "3" * 40,
        tmp_path,
        (),
        settings=Settings.from_env({}),
        downloader=tools.downloader,
        run=tools.run,
        read_back=tools.read_back,
    )
    assert len(tools.commands) == 1 and "--outfile" in tools.commands[0]
    assert set(record["files"]) == {"BF16"}
    assert (tmp_path / "guard-h-BF16.gguf").exists() and not list(tmp_path.glob("*Q*.gguf"))
    assert not (tmp_path / "hf-guard-h").exists()


def test_dropping_the_bf16_file_without_quantization_types_is_refused_before_any_download(tmp_path):
    tools = FakeTools()
    with pytest.raises(ValueError, match="nothing to produce"):
        convert_model(
            "guard-i",
            "org/guard",
            "4" * 40,
            tmp_path,
            (),
            keep_bf16=False,
            settings=Settings.from_env({}),
            downloader=tools.downloader,
            run=tools.run,
        )
    assert not hasattr(tools, "downloaded") and not tools.commands


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Q8_0,Q4_K_M", ("Q8_0", "Q4_K_M")),
        (" Q8_0 , ", ("Q8_0",)),
        ("-", ()),
        ("", ()),
    ],
)
def test_quantization_types_are_parsed_from_the_command_line_text(text, expected):
    assert parse_quants(text) == expected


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
            read_back=tools.read_back,
        )
    assert (tmp_path / "hf-guard-c" / "model.safetensors").exists()
    assert not (tmp_path / "guard-c.json").exists()


def test_a_file_with_bad_weights_is_converted_once_more_before_quantizing(tmp_path):
    tools = FakeTools(checks=[[BadValue("token_embd.weight", 7, 1e37)], []])
    record = convert_model(
        "guard-d",
        "org/guard",
        "e" * 40,
        tmp_path,
        ["Q8_0"],
        settings=Settings.from_env({}),
        downloader=tools.downloader,
        run=tools.run,
        read_back=tools.read_back,
    )
    kinds = ["convert" if "--outfile" in command else command[3] for command in tools.commands]
    assert kinds == ["convert", "convert", "Q8_0"]
    assert len(tools.checked) == 2 and set(record["files"]) == {"Q8_0", "BF16"}


def test_bad_weights_twice_stop_the_run_naming_the_tensors_and_leave_no_file_to_measure(tmp_path):
    tools = FakeTools(
        checks=[[BadValue("token_embd.weight", 7, 1e37)], [BadValue("blk.3.ffn_down.weight", 40, float("inf"))]]
    )
    with pytest.raises(ConvertedWeightsError) as stop:
        convert_model(
            "guard-e",
            "org/guard",
            "f" * 40,
            tmp_path,
            settings=Settings.from_env({}),
            downloader=tools.downloader,
            run=tools.run,
            read_back=tools.read_back,
        )
    message = str(stop.value)
    assert "blk.3.ffn_down.weight[40]" in message and "2 conversions" in message
    assert all("--outfile" in command for command in tools.commands) and len(tools.commands) == 2
    assert not (tmp_path / "guard-e-BF16.gguf").exists() and not (tmp_path / "guard-e.json").exists()
    assert (tmp_path / "hf-guard-e" / "model.safetensors").exists()


class GgufWritingTools(FakeTools):
    """A converter that writes a real GGUF: the first ``flawed`` conversions hold a weight of 1e37."""

    def __init__(self, flawed=0):
        super().__init__()
        self.flawed = flawed

    def run(self, command, check, stdout=None):
        if "--outfile" not in command:
            return super().run(command, check, stdout)
        self.commands.append(command)
        weights = np.array([0.1, -0.2, 0.3, 1.0], dtype=np.float32)
        if len(self.commands) <= self.flawed:
            weights[2] = 1e37
        write_gguf(command[command.index("--outfile") + 1], {"token_embd.weight": weights})


def test_the_default_read_back_checks_the_real_file_with_the_configured_limit(tmp_path):
    tools = GgufWritingTools(flawed=1)
    record = convert_model(
        "guard-f",
        "org/guard",
        "1" * 40,
        tmp_path / "once",
        ["Q8_0"],
        settings=Settings.from_env({"DTG_GGUF_PY": str(tmp_path / "missing")}),
        downloader=tools.downloader,
        run=tools.run,
    )
    assert len(tools.commands) == 3 and "Q8_0" in record["files"]
    strict = Settings.from_env({"DTG_MAX_WEIGHT": "0.5"})
    tools = GgufWritingTools()
    with pytest.raises(ConvertedWeightsError, match=r"token_embd\.weight\[3\] = 1"):
        convert_model(
            "guard-g",
            "org/guard",
            "2" * 40,
            tmp_path / "strict",
            settings=strict,
            downloader=tools.downloader,
            run=tools.run,
        )
