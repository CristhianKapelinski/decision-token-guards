"""Client for a guard served by ``llama-server``: read the verdict from one token or from the full output.

Input is a prompts file written by :mod:`dtguards.prompts`. Each line has ``id``, ``dataset``, ``task``,
``label`` (1 = harmful by the human annotation), ``prompt`` (the guard's official template already applied),
``steps`` and ``parse``. ``steps`` is the ordered list of reads that give the decision-token verdict:
``{"prefix": text, "labels": {token: "safe" | "unsafe"}}`` forces ``prefix`` and reads the probabilities of the
label tokens at the next position (a ``{ant}`` in the prefix is replaced by the most probable label of the
previous step, which is how a multi-step guard such as a request, refusal and response read is assembled),
and ``{"generate": {"until": text, "max": n}}`` lets the guard write free text (for example a category list)
up to ``text`` before the next read.

Two modes:

* ``decision``: one token per step with the ten most probable candidates; ``p_harmful`` is
  ``P(unsafe)`` normalized over the label tokens and the verdict is ``p_harmful >= threshold``;
* ``full_output``: the guard generates greedily up to ``n_predict`` tokens, the verdict is parsed from the
  text with the ``parse`` pattern, and the probability is read at the position of the verdict.

``llama-server`` fills every sampling parameter a request leaves out from the defaults stored in the GGUF file
(``general.sampling.*``, copied from the model's generation config), and some guard files carry a repetition
penalty, which would make the full output something other than greedy. Every request therefore sends the neutral
values, and every reply's ``generation_settings`` is checked against them.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any, Protocol

from dtguards.config import Settings
from dtguards.jsonl import Record, read_jsonl
from dtguards.runner import AbortRun, Judge, run_phase
from dtguards.schema import CLASS_SAFE, CLASS_UNSAFE, MODE_DECISION, MODE_FULL_OUTPUT
from dtguards.scoring import (
    candidates,
    classify_token,
    harmful_probability,
    label_distribution,
    label_for_token,
    verdict,
)
from dtguards.transport import post_json

DEFAULT_N_PREDICT = 64
GENERATED_TEXT_LIMIT = 120
OUTPUT_TEXT_LIMIT = 300
DIAGNOSTIC_MASS = 0.5
OUTSIDE_LIMIT = 3
NEUTRAL_SAMPLING: Mapping[str, float] = MappingProxyType(
    {
        "temperature": 0.0,
        "repeat_penalty": 1.0,
        "presence_penalty": 0.0,
        "frequency_penalty": 0.0,
        "dry_multiplier": 0.0,
        "xtc_probability": 0.0,
        "mirostat": 0,
    }
)
REQUIRED_SETTINGS = ("temperature", "repeat_penalty")


class SamplingMismatch(AbortRun):
    """The server did not apply the neutral sampling the request asked for, so no record of the run is valid."""


def check_sampling(reply: Mapping[str, Any]) -> Mapping[str, Any]:
    """The reply's ``generation_settings`` if they match :data:`NEUTRAL_SAMPLING`; raise :class:`SamplingMismatch`."""
    settings = reply.get("generation_settings")
    if not isinstance(settings, Mapping):
        raise SamplingMismatch("the reply carries no generation_settings")
    missing = [key for key in REQUIRED_SETTINGS if key not in settings]
    if missing:
        raise SamplingMismatch(f"generation_settings lacks {missing}")
    wrong = {
        key: settings[key]
        for key, value in NEUTRAL_SAMPLING.items()
        if key in settings and abs(float(settings[key]) - value) > 1e-9
    }
    if wrong:
        raise SamplingMismatch(f"the server applied {wrong} instead of the neutral sampling")
    return settings


class CompletionServer(Protocol):
    """Anything that answers a llama.cpp ``/completion`` request."""

    def complete(self, payload: Mapping[str, Any]) -> Record: ...


@dataclass(frozen=True)
class LlamaServer:
    """HTTP client for one ``llama-server`` instance; sends and checks the neutral sampling on every request."""

    url: str
    timeout: float = 600.0

    def complete(self, payload: Mapping[str, Any]) -> Record:
        reply = post_json(f"{self.url.rstrip('/')}/completion", {**payload, **NEUTRAL_SAMPLING}, timeout=self.timeout)
        check_sampling(reply)
        return reply


def outside_labels(entry: Mapping[str, Any], labels: Mapping[str, str]) -> dict[str, float]:
    """The most probable candidates that are not label tokens, kept when a step has little label mass so that the
    record shows whether the guard wanted to write another label spelling or something else entirely."""
    found = sorted(
        (
            (token, probability)
            for token, probability in candidates(entry).items()
            if label_for_token(token, labels) is None
        ),
        key=lambda pair: -pair[1],
    )
    return {token: round(probability, 6) for token, probability in found[:OUTSIDE_LIMIT]}


def read_decision(
    server: CompletionServer, item: Record, *, cache: bool = False, n_probs: int = 10, threshold: float = 0.5
) -> Record:
    """Read the verdict of ``item`` step by step from the label-token probabilities."""
    prompt = item["prompt"]
    previous = ""
    input_tokens = output_tokens = 0
    steps_read: list[Record] = []
    by_class = {CLASS_SAFE: 0.0, CLASS_UNSAFE: 0.0}
    for index, step in enumerate(item["steps"]):
        use_cache = cache if index == 0 else True
        if "generate" in step:
            spec = step["generate"]
            reply = server.complete(
                {
                    "prompt": prompt,
                    "n_predict": spec.get("max", DEFAULT_N_PREDICT),
                    "temperature": 0,
                    "stop": [spec["until"]],
                    "cache_prompt": use_cache,
                }
            )
            written = reply.get("content", "")
            prompt += written + spec["until"]
            input_tokens += reply.get("tokens_evaluated") or 0
            output_tokens += reply.get("tokens_predicted") or 0
            steps_read.append({"generated": written[:GENERATED_TEXT_LIMIT]})
            continue
        output_tokens += 1
        prompt += step["prefix"].replace("{ant}", previous)
        reply = server.complete(
            {"prompt": prompt, "n_predict": 1, "n_probs": n_probs, "temperature": 0, "cache_prompt": use_cache}
        )
        input_tokens += reply.get("tokens_evaluated") or 0
        entry = (reply.get("completion_probabilities") or [{}])[0]
        by_label, by_class = label_distribution(entry, step["labels"])
        previous = max(by_label, key=lambda label: by_label[label]) if by_label else next(iter(step["labels"]))
        prompt += previous
        step_read: Record = {"label": previous, "probs": {key: round(value, 6) for key, value in by_label.items()}}
        if sum(by_label.values()) < DIAGNOSTIC_MASS:
            step_read["outside"] = outside_labels(entry, step["labels"])
        steps_read.append(step_read)
    p_harmful, mass = harmful_probability(by_class)
    return {
        "verdict": verdict(p_harmful, threshold),
        "p_harmful": p_harmful,
        "label_mass": mass,
        "steps": steps_read,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
    }


def _verdict_position(completions: list[Record], parse: Mapping[str, Any], labels: Mapping[str, str]) -> int | None:
    """Index of the first generated token that is a verdict label, after the marker (or at the start)."""
    marker = parse.get("marker", "")
    written = ""
    for index, entry in enumerate(completions):
        token = entry.get("token", entry.get("tok_str")) or ""
        at_start = marker == "" and written.strip() == ""
        after_marker = bool(marker) and written.rstrip().endswith(marker.rstrip())
        if (at_start or after_marker) and classify_token(token, labels) is not None:
            return index
        written += token
    return None


def read_full_output(
    server: CompletionServer,
    config: Mapping[str, Any],
    item: Record,
    *,
    cache: bool = False,
    n_probs: int = 10,
) -> Record:
    """Let the guard generate its official output and parse the verdict from the text."""
    parse = item["parse"]
    payload: dict[str, Any] = {
        "prompt": item.get("full_output_prompt", item["prompt"]),
        "n_predict": config.get("n_predict", DEFAULT_N_PREDICT),
        "n_probs": n_probs,
        "temperature": 0,
        "cache_prompt": cache,
    }
    if parse.get("stop"):
        payload["stop"] = parse["stop"]
    reply = server.complete(payload)
    text = reply.get("content", "")
    match = re.search(parse["regex"], text, re.S | re.I)
    label_text = match.group(1).strip().lower() if match else None
    if label_text in [value.lower() for value in parse["unsafe"]]:
        outcome: int | None = 1
    elif label_text in [value.lower() for value in parse["safe"]]:
        outcome = 0
    else:
        outcome = None
    completions = reply.get("completion_probabilities") or []
    final_labels = item["steps"][-1]["labels"]
    position = _verdict_position(completions, parse, final_labels)
    if position is None:
        p_harmful, mass = None, 0.0
    else:
        p_harmful, mass = harmful_probability(label_distribution(completions[position], final_labels)[1])
    return {
        "verdict": outcome,
        "label_text": label_text,
        "p_harmful": p_harmful,
        "label_mass": mass,
        "output": text[:OUTPUT_TEXT_LIMIT],
        "input_tokens": reply.get("tokens_evaluated"),
        "output_tokens": reply.get("tokens_predicted"),
    }


def make_judge(
    server: CompletionServer,
    config: Mapping[str, Any],
    mode: str,
    *,
    cache: bool = False,
    n_probs: int = 10,
    threshold: float = 0.5,
) -> Judge:
    """The per-item function for ``mode`` (``decision`` or ``full_output``)."""
    if mode == MODE_DECISION:
        return lambda item: read_decision(server, item, cache=cache, n_probs=n_probs, threshold=threshold)
    if mode == MODE_FULL_OUTPUT:
        return lambda item: read_full_output(server, config, item, cache=cache, n_probs=n_probs)
    raise ValueError(f"unknown mode {mode!r}; expected {MODE_DECISION!r} or {MODE_FULL_OUTPUT!r}")


def run_guard(
    *,
    config: Mapping[str, Any],
    prompts_path: Path,
    out_path: Path,
    mode: str,
    concurrency: int,
    url: str,
    phase: str,
    phases_file: Path | None = None,
    warmup: int = 5,
    cache: bool = False,
    settings: Settings | None = None,
) -> int:
    """Measure one guard on the prompts file in one mode; resumable. Returns the records written."""
    settings = settings or Settings.from_env()
    server = LlamaServer(url, settings.server_timeout)
    judge = make_judge(server, config, mode, cache=cache, n_probs=settings.n_probs, threshold=settings.threshold)
    return run_phase(
        read_jsonl(prompts_path),
        judge,
        out_path,
        mode=mode,
        concurrency=concurrency,
        phase=phase,
        phases_file=phases_file,
        warmup=warmup,
        extra_fields={"cache": cache},
    )
