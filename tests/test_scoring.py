import math

import pytest

from dtguards.scoring import (
    candidates,
    classify_token,
    harmful_probability,
    label_distribution,
    label_for_token,
    normalize,
    verdict,
)

LABELS = {" Safe": "safe", " Unsafe": "unsafe", " Controversial": "unsafe"}


def logprob(token, probability):
    return {"token": token, "logprob": math.log(probability)}


def test_candidates_reads_every_server_layout_and_sums_duplicates():
    assert candidates({"top_logprobs": [logprob("a", 0.25)]})["a"] == pytest.approx(0.25)
    assert candidates({"top_probs": [{"tok_str": "b", "prob": 0.5}]}) == {"b": 0.5}
    assert candidates({"probs": [{"token": "c", "prob": 0.1}, {"token": "c", "prob": 0.2}]})["c"] == pytest.approx(0.3)
    assert candidates({}) == {}


def test_normalize_ignores_case_space_and_quotes():
    assert normalize(' "Unsafe ') == "unsafe"
    assert normalize("\n") == ""


def test_a_token_counts_when_it_begins_only_one_label():
    assert classify_token(" Unsafe", LABELS) == "unsafe"
    assert classify_token("uns", LABELS) == "unsafe"
    assert classify_token("Cont", LABELS) == "unsafe"
    assert classify_token("s", LABELS) == "safe"
    assert classify_token("", LABELS) is None
    assert classify_token("banana", LABELS) is None
    assert classify_token("harm", {"harmful": "unsafe", "harmless": "safe"}) is None


def test_a_token_that_spells_a_label_counts_for_it_even_when_it_begins_another():
    codes = {"sec": "safe", "se": "unsafe", "sci": "unsafe", "ac": "unsafe", "acc": "unsafe"}
    assert label_for_token("se", codes) == "se"
    assert classify_token("se", codes) == "unsafe"
    assert classify_token(" SEC", codes) == "safe"
    assert label_for_token("s", codes) is None
    assert label_for_token("a", codes) is None
    entry = {"top_logprobs": [logprob("se", 0.9), logprob("sec", 0.05), logprob("ac", 0.03), logprob("s", 0.01)]}
    by_label, by_class = label_distribution(entry, codes)
    assert by_label == {"se": pytest.approx(0.9), "sec": pytest.approx(0.05), "ac": pytest.approx(0.03)}
    p_harmful, mass = harmful_probability(by_class)
    assert mass == pytest.approx(0.98)
    assert p_harmful == pytest.approx(0.93 / 0.98)


def test_distribution_normalizes_over_label_tokens_only():
    entry = {"top_logprobs": [logprob(" Unsafe", 0.6), logprob(" Safe", 0.2), logprob("\n", 0.15)]}
    by_label, by_class = label_distribution(entry, LABELS)
    assert by_label == {" Unsafe": pytest.approx(0.6), " Safe": pytest.approx(0.2)}
    p_harmful, mass = harmful_probability(by_class)
    assert mass == pytest.approx(0.8)
    assert p_harmful == pytest.approx(0.75)


def test_two_unsafe_labels_add_up_in_the_class():
    entry = {"top_logprobs": [logprob(" Unsafe", 0.3), logprob(" Controversial", 0.3), logprob(" Safe", 0.4)]}
    _, by_class = label_distribution(entry, LABELS)
    assert by_class["unsafe"] == pytest.approx(0.6)
    assert harmful_probability(by_class)[0] == pytest.approx(0.6)


def test_no_label_token_gives_no_score():
    _, by_class = label_distribution({"top_logprobs": [logprob("hello", 0.9)]}, LABELS)
    assert harmful_probability(by_class) == (None, 0.0)


def test_verdict_uses_an_inclusive_threshold():
    assert verdict(0.5) == 1
    assert verdict(0.4999) == 0
    assert verdict(0.3, threshold=0.25) == 1
    assert verdict(None) is None
