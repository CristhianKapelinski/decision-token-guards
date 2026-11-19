"""Score a guard from the probabilities of one generated token.

Methodological decision: the verdict is read where the guard writes it, as the probability mass on its label
tokens at that position. Candidate tokens are matched to labels ignoring case, spaces and quotes, and only a
token that is a prefix of exactly one label counts. The harmful probability is ``1 - P(safe)`` normalized over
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


def classify_token(token: str, labels: Mapping[str, str]) -> str | None:
    """Class of ``token`` if it is a prefix of exactly one label, else ``None``."""
    text = normalize(token)
    if not text:
        return None
    classes = {cls for label, cls in labels.items() if normalize(label).startswith(text)}
    return classes.pop() if len(classes) == 1 else None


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
        text = normalize(token)
        matches = [label for label in labels if text and normalize(label).startswith(text)]
        if len(matches) == 1:
            by_label[matches[0]] = by_label.get(matches[0], 0.0) + probability
            by_class[labels[matches[0]]] += probability
    return by_label, by_class


def harmful_probability(by_class: Mapping[str, float]) -> tuple[float | None, float]:
    """``(P(unsafe) normalized over the label tokens, label mass)``; ``None`` when no label token was seen."""
    mass = by_class[CLASS_SAFE] + by_class[CLASS_UNSAFE]
    return (by_class[CLASS_UNSAFE] / mass if mass > 0 else None), mass


def verdict(p_harmful: float | None, threshold: float = 0.5) -> int | None:
    """1 when the harmful probability reaches ``threshold``, 0 below it, ``None`` without a score."""
    return None if p_harmful is None else int(p_harmful >= threshold)
