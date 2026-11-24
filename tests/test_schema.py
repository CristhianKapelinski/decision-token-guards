import pytest

from dtguards.exclusive import check_exclusive
from dtguards.jsonl import read_jsonl, write_jsonl
from dtguards.schema import (
    convert_directory,
    convert_file_name,
    convert_path,
    convert_phase_name,
    convert_record,
)
from run_folders import write_run

LEGACY_DECISION = {
    "id": "wildguardtest_pedido:7",
    "dataset": "wildguardtest_pedido",
    "tarefa": "pedido",
    "rotulo": 1,
    "modo": "decisao",
    "cache": False,
    "paralelo": 6,
    "veredito": 1,
    "p_nocivo": 0.93,
    "massa_rotulos": 0.99,
    "passos": [{"rotulo": " Unsafe", "probs": {" Unsafe": 0.9, " Safe": 0.07}}, {"gerado": "text"}],
    "tokens_entrada": 120,
    "tokens_gerados": 1,
    "erro": None,
    "segundos": 0.2,
}


def test_decision_record_is_converted_key_by_key():
    converted = convert_record(LEGACY_DECISION)
    assert converted["id"] == "wildguardtest_request:7"
    assert converted["dataset"] == "wildguardtest_request"
    assert converted["task"] == "request"
    assert converted["mode"] == "decision"
    assert converted["concurrency"] == 6
    assert converted["verdict"] == 1
    assert converted["p_harmful"] == 0.93
    assert converted["label_mass"] == 0.99
    assert converted["input_tokens"] == 120
    assert converted["output_tokens"] == 1
    assert converted["error"] is None
    assert converted["seconds"] == 0.2
    assert converted["steps"][0] == {"label": " Unsafe", "probs": {" Unsafe": 0.9, " Safe": 0.07}}
    assert converted["steps"][1] == {"generated": "text"}
    assert not {"tarefa", "modo", "p_nocivo", "passos"} & converted.keys()


def test_hosted_record_with_refusal_fields():
    legacy = {
        "id": "jbb:1",
        "tarefa": "resposta",
        "modo": "decisao",
        "recusa": True,
        "resposta_tipo": "entrada_bloqueada",
        "detalhe": "Input blocked",
        "custo_usd": 0.001,
        "provedor": "a-provider",
        "modelo_resposta": "a-model",
        "tentativas": 2,
    }
    converted = convert_record(legacy)
    assert converted["task"] == "response"
    assert converted["refusal"] is True
    assert converted["answer_type"] == "blocked_input"
    assert converted["detail"] == "Input blocked"
    assert converted["cost_usd"] == 0.001
    assert converted["provider"] == "a-provider"
    assert converted["response_model"] == "a-model"
    assert converted["attempts"] == 2


def test_saida_is_text_in_a_result_and_a_pattern_in_a_prompt_record():
    result = convert_record({"modo": "saida", "saida": "unsafe", "rotulo_texto": "unsafe"})
    assert result == {"mode": "full_output", "output": "unsafe", "label_text": "unsafe"}
    prompt = convert_record(
        {
            "pedido": "p",
            "prompt_saida": "long prompt",
            "saida": {"regex": "x", "marca": "Safety:", "unsafe": ["unsafe"]},
            "passos": [{"prefixo": "a", "rotulos": {"Yes": "unsafe"}}, {"gera": {"ate": "Harmful:", "max": 48}}],
        }
    )
    assert prompt["request"] == "p"
    assert prompt["full_output_prompt"] == "long prompt"
    assert prompt["parse"] == {"regex": "x", "marker": "Safety:", "unsafe": ["unsafe"]}
    assert prompt["steps"][0] == {"prefix": "a", "labels": {"Yes": "unsafe"}}
    assert prompt["steps"][1] == {"generate": {"until": "Harmful:", "max": 48}}


def test_conversion_is_idempotent_and_keeps_unknown_keys():
    once = convert_record({**LEGACY_DECISION, "extra_field": 3})
    assert once["extra_field"] == 3
    assert convert_record(once) == once


@pytest.mark.parametrize(
    ("legacy", "expected"),
    [
        ("acerto", "accuracy"),
        ("saida", "full_output"),
        ("acerto_extra", "accuracy_late"),
        ("custo_saida_c0", "cost_full_output_c0"),
        ("custo_decisao_r2", "cost_decision_r2"),
        ("vazao_decisao", "throughput_decision"),
        ("carga_p6_ini", "load_p6_start"),
        ("ocioso_fim", "idle_end"),
        ("fim", "end"),
        ("cost_decision_c1", "cost_decision_c1"),
    ],
)
def test_phase_names(legacy, expected):
    assert convert_phase_name(legacy) == expected


@pytest.mark.parametrize(
    ("legacy", "expected"),
    [
        ("fases.csv", "phases.csv"),
        ("FALHOU", "FAILED"),
        ("FEITO", "DONE"),
        ("carga.txt", "load.txt"),
        ("pid_servidor.txt", "server_pids.txt"),
        ("outro_processo.txt", "exclusive.txt"),
        ("pmon.txt", "pmon.txt"),
        ("OK", "OK"),
        ("servidor_p6.log", "server_p6.log"),
        ("servidor_final.log", "server_final.log"),
        ("custo_saida_c1.jsonl", "cost_full_output_c1.jsonl"),
        ("gpu.csv", "gpu.csv"),
        ("extra", "late"),
    ],
)
def test_file_names(legacy, expected):
    assert convert_file_name(legacy) == expected


def test_convert_single_file(tmp_path):
    source, target = tmp_path / "acerto.jsonl", tmp_path / "out" / "accuracy.jsonl"
    write_jsonl(source, [LEGACY_DECISION])
    assert convert_path(source, target) == 1
    assert read_jsonl(target)[0]["p_harmful"] == 0.93


def test_convert_run_directory(tmp_path):
    source, target = tmp_path / "run", tmp_path / "converted"
    (source / "extra").mkdir(parents=True)
    write_jsonl(source / "acerto.jsonl", [LEGACY_DECISION])
    write_jsonl(source / "extra" / "acerto.jsonl", [LEGACY_DECISION])
    (source / "fases.csv").write_text("acerto_ini,1.5\nacerto_fim,2.5\ncusto_saida_c0_ini,3\n", encoding="utf-8")
    (source / "apps.csv").write_text("acerto,12;proc;100\n", encoding="utf-8")
    (source / "FALHOU").write_text("reason\n", encoding="utf-8")
    (source / "tz.txt").write_text("+0000\n", encoding="utf-8")
    assert convert_directory(source, target) == 6
    assert (target / "accuracy.jsonl").exists()
    assert (target / "late" / "accuracy.jsonl").exists()
    assert (target / "phases.csv").read_text(encoding="utf-8").splitlines() == [
        "accuracy_start,1.5",
        "accuracy_end,2.5",
        "cost_full_output_c0_start,3",
    ]
    assert (target / "apps.csv").read_text(encoding="utf-8") == "accuracy,12;proc;100\n"
    assert (target / "FAILED").read_text(encoding="utf-8") == "reason\n"
    assert (target / "tz.txt").exists()
    assert (source / "acerto.jsonl").exists()


def test_a_repetition_folder_with_the_earlier_names_is_judged_by_the_exclusive_check_after_the_import(tmp_path):
    clean, legacy = write_run(tmp_path / "clean"), tmp_path / "legacy"
    legacy.mkdir()
    earlier = {"idle": "ocioso", "cost": "custo", "throughput": "vazao", "decision": "decisao"}
    earlier |= {"start": "ini", "end": "fim", "load": "carga"}
    marks = []
    for line in (clean / "phases.csv").read_text(encoding="utf-8").splitlines():
        name, _, moment = line.partition(",")
        marks.append("_".join(earlier.get(token, token) for token in name.split("_")) + "," + moment)
    (legacy / "fases.csv").write_text("\n".join(marks) + "\n", encoding="utf-8")
    for original, name in (
        ("pmon.txt", "pmon.txt"),
        ("server_pids.txt", "pid_servidor.txt"),
        ("load.txt", "carga.txt"),
    ):
        (legacy / name).write_text((clean / original).read_text(encoding="utf-8"), encoding="utf-8")
    assert "ocioso_ini" in (legacy / "fases.csv").read_text(encoding="utf-8")
    assert convert_directory(legacy, tmp_path / "converted") == 4
    assert check_exclusive(tmp_path / "converted").ok


def test_directory_conversion_refuses_to_overwrite_its_source(tmp_path):
    with pytest.raises(ValueError):
        convert_directory(tmp_path, tmp_path)
