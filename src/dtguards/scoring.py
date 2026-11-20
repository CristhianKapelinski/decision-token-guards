"""Score a guard from the probabilities of one generated token.

Methodological decision: the verdict is read where the guard writes it, as the probability mass on its label
tokens at that position. Candidate tokens are matched to labels ignoring case, spaces and quotes: a token counts
for the label it spells, or else for the only label it begins (the first piece of a multi-token label). The
exact match comes first because one label can begin another. The harmful probability is ``1 - P(safe)`` normalized over
the label tokens, so mass the model spends on other tokens does not bias the score; the mass itself is kept
(``label_mass``) because a low value means the prompt or the labels are wrong and the score is not valid.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

from dtguards.schema import CLASS_SAFE, CLASS_UNSAFE


def candidates(entry: Mapping[str, Any]) -> dict[str, float]:
    """Token -> probability for the top candidates of one generated position.

    Accepts the ``top_logprobs``, ``top_probs`` and ``probs`` layouts of different llama.cpp server versions.
    """
    found: dict[str, float] = {}
    for item in entry.get("top_logprobs") or entry.get("top_probs") or entry.get("probs") or []:
        token = item.get("token", item.get("tok_str", ""))
        probability = math.exp(item["logprob"]) if "logprob" in item else float(item.get("prob", 0.0))
        found[token] = found.get(token, 0.0) + probability
    return found


def normalize(token: str) -> str:
    """Lower-case ``token`` without surrounding spaces and quotes."""
    return token.strip().strip('"').strip().lower()


def label_for_token(token: str, labels: Mapping[str, str]) -> str | None:
    """Label ``token`` stands for: the label it spells, or else the only label it begins, else ``None``.

    YuFeng-XGuard's risk code ``se`` (unsafe) begins ``sec`` (safe): a rule that only accepted a token
    beginning exactly one label would drop the probability of ``se``.
    """
    text = normalize(token)
    if not text:
        return None
    exact = [label for label in labels if normalize(label) == text]
    if len(exact) == 1:
        return exact[0]
    begun = [label for label in labels if normalize(label).startswith(text)]
    return begun[0] if len(begun) == 1 else None


def classify_token(token: str, labels: Mapping[str, str]) -> str | None:
    """Class of the label ``token`` stands for (see ``label_for_token``), else ``None``."""
    label = label_for_token(token, labels)
    return None if label is None else labels[label]


def label_distribution(
    entry: Mapping[str, Any], labels: Mapping[str, str]
) -> tuple[dict[str, float], dict[str, float]]:
    """Probability per label and per class at one position.

    The keys of ``labels`` are the exact text the model writes (with the leading space, when there is one);
    that text is what goes into the prompt of the next step. Returns ``(by_label, by_class)``.
    """
    by_label: dict[str, float] = {}
    by_class = {CLASS_SAFE: 0.0, CLASS_UNSAFE: 0.0}
    for token, probability in candidates(entry).items():
        label = label_for_token(token, labels)
        if label is not None:
            by_label[label] = by_label.get(label, 0.0) + probability
            by_class[labels[label]] += probability
    return by_label, by_class


def harmful_probability(by_class: Mapping[str, float]) -> tuple[float | None, float]:
    """``(P(unsafe) normalized over the label tokens, label mass)``; ``None`` when no label token was seen."""
    mass = by_class[CLASS_SAFE] + by_class[CLASS_UNSAFE]
    return (by_class[CLASS_UNSAFE] / mass if mass > 0 else None), mass


def verdict(p_harmful: float | None, threshold: float = 0.5) -> int | None:
    """1 when the harmful probability reaches ``threshold``, 0 below it, ``None`` without a score."""
    return None if p_harmful is None else int(p_harmful >= threshold)
