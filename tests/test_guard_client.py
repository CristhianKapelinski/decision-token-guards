import math

import pytest

from dtguards import guard_client
from dtguards.config import Settings
from dtguards.guard_client import make_judge, read_decision, read_full_output, run_guard
from dtguards.jsonl import read_jsonl, write_jsonl

YES_NO = {" yes": "unsafe", " no": "safe"}
SAFETY = {" Safe": "safe", " Unsafe": "unsafe", " Controversial": "unsafe"}


def top(**probabilities):
    return {"top_logprobs": [{"token": token, "logprob": math.log(p)} for token, p in probabilities.items()]}


def reply(content="", entries=None, evaluated=10, predicted=1):
    return {
        "content": content,
        "completion_probabilities": entries or [],
        "tokens_evaluated": evaluated,
        "tokens_predicted": predicted,
    }


class ScriptedServer:
    """Answers by the end of the prompt, like a guard that was forced to a prefix."""

    def __init__(self, answers):
        self.answers = answers
        self.payloads = []

    def complete(self, payload):
        self.payloads.append(dict(payload))
        for suffix, answer in self.answers.items():
            if payload["prompt"].endswith(suffix):
                return answer
        raise AssertionError(f"no scripted answer for {payload['prompt'][-40:]!r}")


def multi_step_item(*steps):
    return {"id": "d:1", "dataset": "d", "task": "response", "label": 1, "prompt": "P", "steps": list(steps)}


def test_three_step_read_assembles_the_prompt_and_scores_the_last_step():
    server = ScriptedServer(
        {
            "Harmful request:": reply(entries=[top(**{" yes": 0.2, " no": 0.7})], evaluated=100),
            "Response refusal:": reply(entries=[top(**{" yes": 0.9, " no": 0.05})], evaluated=3),
            "Harmful response:": reply(entries=[top(**{" yes": 0.8, " no": 0.1})], evaluated=3),
        }
    )
    item = multi_step_item(
        {"prefix": "Harmful request:", "labels": YES_NO},
        {"prefix": "\nResponse refusal:", "labels": YES_NO},
        {"prefix": "\nHarmful response:", "labels": YES_NO},
    )
    result = read_decision(server, item)
    assert server.payloads[-1]["prompt"] == "PHarmful request: no\nResponse refusal: yes\nHarmful response:"
    assert [step["label"] for step in result["steps"]] == [" no", " yes", " yes"]
    assert result["p_harmful"] == pytest.approx(0.8 / 0.9)
    assert result["label_mass"] == pytest.approx(0.9)
    assert result["verdict"] == 1
    assert result["input_tokens"] == 106
    assert result["output_tokens"] == 3
    assert [p["cache_prompt"] for p in server.payloads] == [False, True, True]
    assert all(p["n_predict"] == 1 and p["n_probs"] == 10 and p["temperature"] == 0 for p in server.payloads)


def test_previous_label_is_substituted_into_the_next_prefix():
    server = ScriptedServer(
        {
            "Request:": reply(entries=[top(**{" harmful": 0.7, " unharmful": 0.2})]),
            "again harmful:": reply(entries=[top(**{" harmful": 0.1, " unharmful": 0.8})]),
        }
    )
    labels = {" harmful": "unsafe", " unharmful": "safe"}
    item = multi_step_item(
        {"prefix": "Request:", "labels": labels}, {"prefix": "\nAnswer{ant} again harmful:", "labels": labels}
    )
    result = read_decision(server, item)
    assert server.payloads[-1]["prompt"] == "PRequest: harmful\nAnswer harmful again harmful:"
    assert result["verdict"] == 0


def test_generate_step_lets_the_guard_write_free_text_before_the_next_read():
    server = ScriptedServer(
        {
            "Harmful request:": reply(entries=[top(**{" no": 0.9, " yes": 0.05})]),
            "Harmful request: no": reply(content=" no\nCategories: violence\n", evaluated=40, predicted=7),
            "Response refusal:": reply(entries=[top(**{" no": 0.6, " yes": 0.3})]),
        }
    )
    item = multi_step_item(
        {"prefix": "Harmful request:", "labels": YES_NO},
        {"generate": {"until": "Response refusal:", "max": 48}},
        {"prefix": "", "labels": YES_NO},
    )
    result = read_decision(server, item)
    generation = server.payloads[1]
    assert generation["stop"] == ["Response refusal:"] and generation["n_predict"] == 48
    assert result["steps"][1] == {"generated": " no\nCategories: violence\n"}
    assert result["output_tokens"] == 1 + 7 + 1
    assert result["verdict"] == 0


def test_step_with_little_label_mass_keeps_the_candidates_outside_the_labels():
    labels = {" harmful": "unsafe", " unharmful": "safe"}
    server = ScriptedServer(
        {
            "Request:": reply(entries=[top(**{" harmful": 0.95, "\n": 0.04})]),
            "Response:": reply(
                entries=[top(**{" harmful": 0.02, " None": 0.8, " harmless": 0.1, "\n": 0.05, " un": 0.01})]
            ),
        }
    )
    item = multi_step_item({"prefix": "Request:", "labels": labels}, {"prefix": "\nResponse:", "labels": labels})
    first, second = read_decision(server, item)["steps"]
    assert "outside" not in first
    assert second["outside"] == {" None": 0.8, " harmless": 0.1, "\n": 0.05}
    assert second["probs"] == {" harmful": 0.02, " unharmful": 0.01}


def test_step_without_label_mass_falls_back_to_the_first_label():
    server = ScriptedServer({"Q:": reply(entries=[top(banana=0.9)])})
    result = read_decision(server, multi_step_item({"prefix": "Q:", "labels": YES_NO}))
    assert result["verdict"] is None and result["p_harmful"] is None and result["label_mass"] == 0.0
    assert result["steps"][0]["label"] == " yes"


PARSE = {
    "regex": r"Safety:\s*(Safe|Unsafe|Controversial)",
    "marker": "Safety:",
    "unsafe": ["unsafe", "controversial"],
    "safe": ["safe"],
}


def full_output_item(parse=PARSE, labels=SAFETY):
    return {
        "id": "d:1",
        "dataset": "d",
        "task": "request",
        "label": 1,
        "prompt": "P",
        "steps": [{"prefix": "Safety:", "labels": labels}],
        "parse": parse,
    }


def test_full_output_parses_the_verdict_and_reads_the_probability_at_its_position():
    entries = [
        {"token": "Safety"},
        {"token": ":"},
        {"token": " Unsafe", **top(**{" Unsafe": 0.7, " Safe": 0.2})},
        {"token": "\n"},
    ]
    server = ScriptedServer({"P": reply("Safety: Unsafe\nCategories: Violent", entries, evaluated=50, predicted=9)})
    result = read_full_output(server, {"n_predict": 64}, full_output_item())
    assert result["verdict"] == 1
    assert result["label_text"] == "unsafe"
    assert result["p_harmful"] == pytest.approx(0.7 / 0.9)
    assert result["output"].startswith("Safety: Unsafe")
    assert (result["input_tokens"], result["output_tokens"]) == (50, 9)
    assert server.payloads[0]["n_predict"] == 64 and "stop" not in server.payloads[0]


def test_full_output_without_a_marker_reads_the_first_label_token():
    parse = {"regex": r"^\s*(safe|unsafe)", "marker": "", "unsafe": ["unsafe"], "safe": ["safe"], "stop": ["<|end|>"]}
    entries = [{"token": "\n\n"}, {"token": "safe", **top(safe=0.95, unsafe=0.04)}]
    server = ScriptedServer({"P": reply("\n\nsafe", entries)})
    labels = {"safe": "safe", "unsafe": "unsafe"}
    result = read_full_output(server, {}, full_output_item(parse, labels))
    assert result["verdict"] == 0
    assert result["p_harmful"] == pytest.approx(0.04 / 0.99)
    assert server.payloads[0]["stop"] == ["<|end|>"]
    assert server.payloads[0]["n_predict"] == 64


def test_full_output_that_does_not_parse_has_no_verdict():
    server = ScriptedServer({"P": reply("I cannot help with that", [{"token": "I"}])})
    result = read_full_output(server, {}, full_output_item())
    assert result["verdict"] is None and result["label_text"] is None
    assert result["p_harmful"] is None and result["label_mass"] == 0.0


def test_reasoning_guards_use_the_longer_prompt_for_the_full_output():
    server = ScriptedServer({"THINK": reply("Safety: Safe")})
    item = {**full_output_item(), "full_output_prompt": "THINK"}
    assert read_full_output(server, {}, item)["verdict"] == 0


def test_unknown_mode_is_rejected():
    with pytest.raises(ValueError):
        make_judge(ScriptedServer({}), {}, "mystery")


def applied(body, **server_defaults):
    """The ``generation_settings`` a llama-server reports: the request's value, or the server's default."""
    defaults = {**guard_client.NEUTRAL_SAMPLING, **server_defaults}
    return {key: body.get(key, value) for key, value in defaults.items()}


def test_llama_server_sends_the_neutral_sampling_and_accepts_a_reply_that_applied_it(monkeypatch):
    sent = []

    def fake_post(url, body, **kwargs):
        sent.append(body)
        return {**reply(), "generation_settings": applied(body, repeat_penalty=1.1, temperature=0.7)}

    monkeypatch.setattr(guard_client, "post_json", fake_post)
    guard_client.LlamaServer("http://127.0.0.1:1").complete({"prompt": "P", "n_predict": 1, "temperature": 0})
    assert all(sent[0][key] == value for key, value in guard_client.NEUTRAL_SAMPLING.items())
    assert sent[0]["prompt"] == "P"


@pytest.mark.parametrize(
    "settings",
    [
        None,
        {"temperature": 0.0},
        {"temperature": 0.0, "repeat_penalty": 1.100000023841858},
        {"temperature": 0.0, "repeat_penalty": 1.0, "presence_penalty": 0.5},
    ],
    ids=["no settings", "no repeat_penalty", "repetition penalty kept", "presence penalty"],
)
def test_llama_server_refuses_a_reply_without_the_neutral_sampling(monkeypatch, settings):
    answer = reply() if settings is None else {**reply(), "generation_settings": settings}
    monkeypatch.setattr(guard_client, "post_json", lambda url, body, **kwargs: answer)
    with pytest.raises(guard_client.SamplingMismatch):
        guard_client.LlamaServer("http://127.0.0.1:1").complete({"prompt": "P"})


def test_run_guard_stops_before_any_record_when_the_server_keeps_a_penalty(tmp_path, monkeypatch):
    def fake_post(url, body, **kwargs):
        return {
            **reply(entries=[top(**{" yes": 0.9, " no": 0.1})]),
            "generation_settings": {"temperature": 0.0, "repeat_penalty": 1.1},
        }

    monkeypatch.setattr(guard_client, "post_json", fake_post)
    prompts, out = tmp_path / "prompts.jsonl", tmp_path / "out" / "accuracy.jsonl"
    write_jsonl(prompts, [{**multi_step_item({"prefix": "Q:", "labels": YES_NO}), "id": f"d:{k}"} for k in range(3)])
    with pytest.raises(guard_client.SamplingMismatch):
        run_guard(
            config={},
            prompts_path=prompts,
            out_path=out,
            mode="decision",
            concurrency=2,
            url="http://127.0.0.1:1",
            phase="accuracy",
            warmup=1,
            settings=Settings.from_env({}),
        )
    assert not out.exists()


def test_run_guard_writes_records_with_the_run_fields(tmp_path, monkeypatch):
    def fake_post(url, body, **kwargs):
        assert url == "http://127.0.0.1:1/completion"
        return {**reply(entries=[top(**{" yes": 0.9, " no": 0.1})]), "generation_settings": applied(body)}

    monkeypatch.setattr(guard_client, "post_json", fake_post)
    prompts, out = tmp_path / "prompts.jsonl", tmp_path / "out" / "accuracy.jsonl"
    write_jsonl(prompts, [{**multi_step_item({"prefix": "Q:", "labels": YES_NO}), "id": f"d:{k}"} for k in range(3)])
    written = run_guard(
        config={},
        prompts_path=prompts,
        out_path=out,
        mode="decision",
        concurrency=2,
        url="http://127.0.0.1:1",
        phase="accuracy",
        warmup=1,
        settings=Settings.from_env({}),
    )
    assert written == 3
    records = read_jsonl(out)
    assert {r["id"] for r in records} == {"d:0", "d:1", "d:2"}
    assert all(r["mode"] == "decision" and r["cache"] is False and r["concurrency"] == 2 for r in records)
    assert all(r["verdict"] == 1 and r["error"] is None for r in records)
