"""Record vocabulary and the importer for results written with the earlier, non-English key names.

The constants below are the canonical names used by every module. The ``LEGACY_*`` tables map the
Portuguese keys, values and phase names that the first measurement runs wrote to those names, so a result
file or a whole run folder produced by those runs can be converted once with ``dtguards schema convert``.
Conversion is idempotent: a record that already uses the canonical names is returned unchanged, and an
unknown key is kept as it is so no measurement is lost.
"""

from __future__ import annotations

import re
import shutil
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from dtguards.jsonl import Record, iter_jsonl, write_jsonl

TASK_REQUEST = "request"
TASK_RESPONSE = "response"
MODE_DECISION = "decision"
MODE_FULL_OUTPUT = "full_output"
CLASS_SAFE = "safe"
CLASS_UNSAFE = "unsafe"
ANSWER_BLOCKED_INPUT = "blocked_input"

PHASE_ACCURACY = "accuracy"
PHASE_FULL_OUTPUT = "full_output"

LEGACY_FIELDS: dict[str, str] = {
    "tarefa": "task",
    "pedido": "request",
    "resposta": "response",
    "rotulo": "label",
    "modo": "mode",
    "paralelo": "concurrency",
    "veredito": "verdict",
    "p_nocivo": "p_harmful",
    "massa_rotulos": "label_mass",
    "erro": "error",
    "segundos": "seconds",
    "tokens_entrada": "input_tokens",
    "tokens_gerados": "output_tokens",
    "recusa": "refusal",
    "custo_usd": "cost_usd",
    "provedor": "provider",
    "modelo_resposta": "response_model",
    "resposta_tipo": "answer_type",
    "detalhe": "detail",
    "rotulo_texto": "label_text",
    "tentativas": "attempts",
    "passos": "steps",
    "prompt_saida": "full_output_prompt",
}
# "saida" is the generated text in a result record and the verdict pattern in a prompt record.
LEGACY_OUTPUT_TEXT = ("saida", "output")
LEGACY_OUTPUT_PARSE = ("saida", "parse")
LEGACY_STEP_FIELDS: dict[str, str] = {
    "prefixo": "prefix",
    "rotulos": "labels",
    "gera": "generate",
    "rotulo": "label",
    "gerado": "generated",
}
LEGACY_GENERATE_FIELDS: dict[str, str] = {"ate": "until"}
LEGACY_PARSE_FIELDS: dict[str, str] = {"marca": "marker"}
LEGACY_VALUES: dict[str, dict[str, str]] = {
    "task": {"pedido": TASK_REQUEST, "resposta": TASK_RESPONSE},
    "mode": {"saida": MODE_FULL_OUTPUT, "decisao": MODE_DECISION},
    "answer_type": {"entrada_bloqueada": ANSWER_BLOCKED_INPUT},
}
LEGACY_DATASETS: dict[str, str] = {
    "wildguardtest_pedido": "wildguardtest_request",
    "wildguardtest_resposta": "wildguardtest_response",
}
LEGACY_PHASE_TOKENS: dict[str, str] = {
    "acerto": PHASE_ACCURACY,
    "saida": PHASE_FULL_OUTPUT,
    "custo": "cost",
    "vazao": "throughput",
    "extra": "late",
    "decisao": MODE_DECISION,
    "ocioso": "idle",
    "carga": "load",
    "ini": "start",
    "fim": "end",
}
LEGACY_FILE_NAMES: dict[str, str] = {
    "fases.csv": "phases.csv",
    "avisos.txt": "warnings.txt",
    "imagem.txt": "image.txt",
    "carga.txt": "load.txt",
    "pid_servidor.txt": "server_pids.txt",
    "outro_processo.txt": "exclusive.txt",
    "medicao.log": "measurement.log",
    "FALHOU": "FAILED",
    "FEITO": "DONE",
    "extra": "late",
}
_LEGACY_SERVER_LOG = re.compile(r"^servidor_(p\d+|final)\.log$")
_PHASE_TABLES = ("fases.csv", "phases.csv", "apps.csv")


def _rename(mapping: Mapping[str, str], record: Mapping[str, Any]) -> Record:
    return {mapping.get(key, key): value for key, value in record.items()}


def _convert_step(step: Mapping[str, Any]) -> Record:
    converted = _rename(LEGACY_STEP_FIELDS, step)
    if isinstance(converted.get("generate"), Mapping):
        converted["generate"] = _rename(LEGACY_GENERATE_FIELDS, converted["generate"])
    return converted


def convert_dataset(value: str) -> str:
    """Map a legacy dataset name, or the dataset prefix of an item id, to the canonical name."""
    prefix, separator, rest = value.partition(":")
    return LEGACY_DATASETS.get(prefix, prefix) + separator + rest


def convert_record(record: Mapping[str, Any]) -> Record:
    """Return ``record`` with canonical keys, values and nested step fields."""
    converted: Record = {}
    for key, value in record.items():
        if key == LEGACY_OUTPUT_TEXT[0]:
            key = LEGACY_OUTPUT_TEXT[1] if isinstance(value, str) else LEGACY_OUTPUT_PARSE[1]
            if isinstance(value, Mapping):
                value = _rename(LEGACY_PARSE_FIELDS, value)
        else:
            key = LEGACY_FIELDS.get(key, key)
        if key == "steps" and isinstance(value, list):
            value = [_convert_step(step) if isinstance(step, Mapping) else step for step in value]
        elif key in ("dataset", "id") and isinstance(value, str):
            value = convert_dataset(value)
        elif key in LEGACY_VALUES and isinstance(value, str):
            value = LEGACY_VALUES[key].get(value, value)
        converted[key] = value
    return converted


def convert_phase_name(name: str) -> str:
    """Map a legacy phase name such as ``custo_saida_c0`` to ``cost_full_output_c0``."""
    return "_".join(LEGACY_PHASE_TOKENS.get(token, token) for token in name.split("_"))


def convert_file_name(name: str) -> str:
    """Map a legacy file or folder name inside a run folder to its canonical name."""
    if name in LEGACY_FILE_NAMES:
        return LEGACY_FILE_NAMES[name]
    server_log = _LEGACY_SERVER_LOG.match(name)
    if server_log:
        return f"server_{server_log.group(1)}.log"
    if name.endswith(".jsonl"):
        return convert_phase_name(name[: -len(".jsonl")]) + ".jsonl"
    return name


def convert_jsonl(source: str | Path, target: str | Path) -> int:
    """Convert every record of a JSON Lines file; returns the number of records written."""
    return write_jsonl(target, (convert_record(record) for record in iter_jsonl(source)))


def _convert_phase_table(source: Path, target: Path) -> None:
    lines = []
    for line in source.read_text(encoding="utf-8").splitlines():
        name, separator, rest = line.partition(",")
        lines.append(convert_phase_name(name) + separator + rest)
    target.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


def convert_directory(source: Path, target: Path) -> int:
    """Convert a run folder (result files, phase tables and markers) into ``target``; returns files written."""
    if target.resolve() == source.resolve():
        raise ValueError("the target folder must differ from the source folder")
    written = 0
    for path in sorted(source.rglob("*")):
        if not path.is_file():
            continue
        relative = path.relative_to(source)
        destination = target.joinpath(*(convert_file_name(part) for part in relative.parts))
        destination.parent.mkdir(parents=True, exist_ok=True)
        if path.suffix == ".jsonl":
            convert_jsonl(path, destination)
        elif path.name in _PHASE_TABLES:
            _convert_phase_table(path, destination)
        else:
            shutil.copy2(path, destination)
        written += 1
    return written


def convert_path(source: Path, target: Path) -> int:
    """Convert one JSON Lines file or a whole run folder; returns records or files written."""
    if source.is_dir():
        return convert_directory(source, target)
    return convert_jsonl(source, target)
