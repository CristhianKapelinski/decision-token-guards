import hashlib

import pytest

from dtguards import hub as hub_module
from dtguards.hub import download, fetch_url, sha256_file

REPO, REVISION = "org/model", "a" * 40
WEIGHTS = bytes(range(256)) * 40
CONFIG = b'{"model_type": "x"}'


@pytest.fixture(autouse=True)
def no_waiting(monkeypatch):
    monkeypatch.setattr(hub_module.time, "sleep", lambda seconds: None)


def populate(hub):
    hub.add_file(REPO, REVISION, "config.json", CONFIG)
    hub.add_file(REPO, REVISION, "model.safetensors", WEIGHTS)
    hub.add_file(REPO, REVISION, "notes/readme.md", b"not wanted")
    hub.add_file(REPO, REVISION, "nested/tokenizer.model", b"vocab")


def test_download_selects_by_pattern_and_fetches_in_ranges(hub, hub_settings, tmp_path):
    populate(hub)
    dest = tmp_path / "files"
    entries = download(REPO, REVISION, dest, settings=hub_settings, chunk_bytes=1000)
    assert sorted(entry["path"] for entry in entries) == ["config.json", "model.safetensors", "nested/tokenizer.model"]
    assert (dest / "model.safetensors").read_bytes() == WEIGHTS
    assert (dest / "config.json").read_bytes() == CONFIG
    assert (dest / "nested" / "tokenizer.model").read_bytes() == b"vocab"
    assert not (dest / "notes").exists()
    weight_requests = [path for path in hub.resolve_requests() if path.endswith("model.safetensors")]
    assert len(weight_requests) == -(-len(WEIGHTS) // 1000)


def test_explicit_patterns_and_token_header(hub, hub_settings, tmp_path):
    populate(hub)
    entries = download(REPO, REVISION, tmp_path / "files", ["*.json"], settings=hub_settings)
    assert [entry["path"] for entry in entries] == ["config.json"]
    headers = [h for path, h in hub.requests if "/resolve/" in path]
    assert headers and all(h["Authorization"] == "Bearer test-token" for h in headers)


def test_a_complete_file_is_not_downloaded_again(hub, hub_settings, tmp_path):
    populate(hub)
    dest = tmp_path / "files"
    download(REPO, REVISION, dest, settings=hub_settings)
    first = len(hub.resolve_requests())
    download(REPO, REVISION, dest, settings=hub_settings)
    assert len(hub.resolve_requests()) == first


def test_digest_mismatch_is_an_error(hub, hub_settings, tmp_path):
    populate(hub)
    hub.corrupt.add("model.safetensors")
    with pytest.raises(RuntimeError, match="sha256 differs"):
        download(REPO, REVISION, tmp_path / "files", ["*.safetensors"], settings=hub_settings)


def test_a_transient_server_error_is_retried(hub, hub_settings, tmp_path):
    populate(hub)
    hub.fail_first.add("model.safetensors")
    dest = tmp_path / "files"
    download(REPO, REVISION, dest, ["*.safetensors"], settings=hub_settings, chunk_bytes=len(WEIGHTS))
    assert (dest / "model.safetensors").read_bytes() == WEIGHTS


def test_dataset_repositories_use_the_datasets_route(hub, hub_settings, tmp_path):
    hub.add_file("org/data", REVISION, "train.csv", b"a,b\n1,2\n", kind="datasets")
    dest = tmp_path / "files"
    download("org/data", REVISION, dest, ["*.csv"], repo_type="datasets", settings=hub_settings)
    assert (dest / "train.csv").read_bytes() == b"a,b\n1,2\n"
    assert "/datasets/org/data/resolve/" + REVISION + "/train.csv" in hub.resolve_requests()


def test_sha256_file_and_plain_url_download(hub, tmp_path):
    hub.add_file(REPO, REVISION, "config.json", CONFIG)
    target = tmp_path / "out" / "config.json"
    digest = fetch_url(f"{hub.url}/{REPO}/resolve/{REVISION}/config.json", target)
    assert digest == sha256_file(target) == hashlib.sha256(CONFIG).hexdigest()
