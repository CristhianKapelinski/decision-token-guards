import json

from dtguards.queues import GuardEntry
from dtguards.templates import fetch_template, fetch_templates, load_template

REVISION = "e" * 40


def info(template, bos="<s>", eos="</s>"):
    return {"config": {"tokenizer_config": {"chat_template": template, "bos_token": bos, "eos_token": eos}}}


def test_inline_string_template(hub, hub_settings):
    hub.revisions[("org/a", REVISION)] = info("{{ messages }}")
    record = fetch_template("a", "org/a", REVISION, hub_settings)
    assert record == {
        "name": "a",
        "repo": "org/a",
        "revision": REVISION,
        "chat_template": "{{ messages }}",
        "bos_token": "<s>",
        "eos_token": "</s>",
    }


def test_named_templates_keep_the_default(hub, hub_settings):
    templates = [{"name": "tool_use", "template": "T"}, {"name": "default", "template": "D"}]
    hub.revisions[("org/b", REVISION)] = info(templates)
    assert fetch_template("b", "org/b", REVISION, hub_settings)["chat_template"] == "D"
    hub.revisions[("org/c", REVISION)] = info([{"name": "only", "template": "O"}])
    assert fetch_template("c", "org/c", REVISION, hub_settings)["chat_template"] == "O"


def test_template_in_a_separate_file_is_read_at_the_same_revision(hub, hub_settings):
    hub.revisions[("org/d", REVISION)] = info(None)
    hub.add_file("org/d", REVISION, "chat_template.jinja", b"{{ separate }}")
    assert fetch_template("d", "org/d", REVISION, hub_settings)["chat_template"] == "{{ separate }}"


def test_guard_without_any_template_gets_none(hub, hub_settings):
    hub.revisions[("org/e", REVISION)] = info(None, bos=None, eos=None)
    record = fetch_template("e", "org/e", REVISION, hub_settings)
    assert record["chat_template"] is None and record["bos_token"] is None


def test_fetch_templates_writes_one_file_per_guard(hub, hub_settings, tmp_path):
    hub.revisions[("org/a", REVISION)] = info("{{ x }}")
    entries = [GuardEntry("guard-a", "org/a", REVISION, ("Q8_0",))]
    fetch_templates(entries, tmp_path / "templates", hub_settings)
    written = json.loads((tmp_path / "templates" / "guard-a.json").read_text(encoding="utf-8"))
    assert written["chat_template"] == "{{ x }}" and written["name"] == "guard-a"
    assert load_template(tmp_path / "templates", "guard-a") == written
    assert load_template(tmp_path / "templates", "absent") == {}
