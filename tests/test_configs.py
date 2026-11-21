import re

import pytest

from dtguards.config import Settings
from dtguards.queues import (
    load_guard_config,
    load_guards,
    load_hosted_decision,
    load_local_decision,
    read_table,
)
from dtguards.templates import load_template

CONFIGS = Settings.from_env({}).config_dir
PRECISIONS = {"Q8_0", "Q4_K_M", "BF16"}


def test_guard_queue_matches_configs_and_templates():
    guards = load_guards(CONFIGS / "guards.tsv")
    assert len({g.name for g in guards}) == len(guards) == 26
    for guard in guards:
        assert re.fullmatch(r"[0-9a-f]{40}", guard.revision), guard.name
        assert set(guard.precisions) <= PRECISIONS and "Q8_0" in guard.precisions, guard.name
        config = load_guard_config(CONFIGS, guard.name)
        assert config["name"] == guard.name and config["n_predict"] > 0
        template = load_template(CONFIGS / "templates", guard.name)
        assert (template["name"], template["repo"], template["revision"]) == (guard.name, guard.repo, guard.revision)
    assert {p.stem for p in (CONFIGS / "guards").glob("*.json")} == {g.name for g in guards}
    assert {p.stem for p in (CONFIGS / "templates").glob("*.json")} == {g.name for g in guards}


def test_guard_configs_use_known_keys_with_valid_values():
    for guard in load_guards(CONFIGS / "guards.tsv"):
        config = load_guard_config(CONFIGS, guard.name)
        known = {"name", "family", "n_predict", "parallel", "context", "throughput_context", "template_date"}
        assert set(config) <= known, guard.name
        for key in ("parallel", "context", "throughput_context"):
            assert isinstance(config.get(key, 1), int) and config.get(key, 1) > 0, (guard.name, key)


def test_shieldgemma_9b_runs_the_throughput_phase_with_the_context_its_global_attention_can_hold():
    # Gemma 2 keeps the whole context in its global-attention layers; the largest prompt of that phase has
    # 1,020 tokens and the guard generates at most n_predict more
    config = load_guard_config(CONFIGS, "shieldgemma-9b")
    assert config["throughput_context"] == 2048 >= 1020 + config["n_predict"]


def test_decision_queues():
    local = load_local_decision(CONFIGS / "decision_local.tsv")
    assert len(local) == 20
    assert all(entry.prefix and set(entry.precisions) <= PRECISIONS for entry in local)
    assert [entry.name for entry in local if entry.repo == "-"] == ["openjev-flash-9b"]
    assert all(re.fullmatch(r"[0-9a-f]{40}", entry.revision) for entry in local if entry.repo != "-")
    # the two decision models above 9B run only in 4 bits, on a 24 GB GPU; together with the 20 above, 22 open models
    large = load_local_decision(CONFIGS / "decision_local_24gb.tsv")
    assert [entry.name for entry in large] == ["granite-switch-30b", "pplx-decider-v1-27b"]
    assert all(tuple(entry.precisions) == ("Q4_K_M",) and entry.prefix for entry in large)
    assert [entry.name for entry in large if entry.repo == "-"] == ["pplx-decider-v1-27b"]
    assert all(re.fullmatch(r"[0-9a-f]{40}", entry.revision) for entry in large if entry.repo != "-")
    assert not {entry.name for entry in large} & {entry.name for entry in local}
    hosted = load_hosted_decision(CONFIGS / "decision_hosted.tsv")
    assert len(hosted) == 18 and len({h.name for h in hosted}) == 18
    assert sorted(h.name for h in hosted if h.free) == ["pplx-decider-flash-v1.3", "pplx-decider-v1.3"]
    assert {"pplx-decider-v1.2", "pplx-decider-flash-v1.2"} <= {h.name for h in hosted}


def test_read_table_skips_comments_and_rejects_short_rows(tmp_path):
    path = tmp_path / "queue.tsv"
    path.write_text("# comment\n\na\tb\tc\n  d e f  \n", encoding="utf-8")
    assert read_table(path, 3) == [["a", "b", "c"], ["d", "e", "f"]]
    path.write_text("a\tb\n", encoding="utf-8")
    with pytest.raises(ValueError, match="expected 3 columns"):
        read_table(path, 3)


def test_unknown_guard_config_is_a_file_error():
    with pytest.raises(FileNotFoundError):
        load_guard_config(CONFIGS, "no-such-guard")
