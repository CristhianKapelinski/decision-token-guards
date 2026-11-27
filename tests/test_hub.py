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


WRONG = "0" * 64
ONE_CHUNK = len(WEIGHTS)  # one request per download of the weights


def weight_downloads(hub):
    return len([path for path in hub.resolve_requests() if path.endswith("model.safetensors")])


def damaged_reads(monkeypatch, wrong_reads):
    """The first ``wrong_reads`` digests of any file come out wrong, as when the page cache holds flipped bits.

    Returns the list that records every read.
    """
    real, reads = hub_module.sha256_file, []

    def read(path):
        reads.append(str(path))
        digest = real(path)
        return WRONG if len(reads) <= wrong_reads else digest

    monkeypatch.setattr(hub_module, "sha256_file", read)
    return reads


def test_a_file_with_the_right_digest_is_read_once_and_fetched_once(hub, hub_settings, tmp_path, monkeypatch):
    populate(hub)
    reads = damaged_reads(monkeypatch, 0)
    dest = tmp_path / "files"
    download(REPO, REVISION, dest, ["*.safetensors"], settings=hub_settings, chunk_bytes=ONE_CHUNK)
    assert (dest / "model.safetensors").read_bytes() == WEIGHTS
    assert len(reads) == 1 and weight_downloads(hub) == 1


def test_a_digest_wrong_only_on_the_first_read_does_not_download_again(hub, hub_settings, tmp_path, monkeypatch):
    populate(hub)
    reads = damaged_reads(monkeypatch, 1)
    dest = tmp_path / "files"
    download(REPO, REVISION, dest, ["*.safetensors"], settings=hub_settings, chunk_bytes=ONE_CHUNK)
    assert (dest / "model.safetensors").read_bytes() == WEIGHTS
    assert len(reads) == 2 and weight_downloads(hub) == 1


def test_a_digest_wrong_on_two_reads_downloads_the_file_again(hub, hub_settings, tmp_path, monkeypatch):
    populate(hub)
    reads = damaged_reads(monkeypatch, 2)
    dest = tmp_path / "files"
    download(REPO, REVISION, dest, ["*.safetensors"], settings=hub_settings, chunk_bytes=ONE_CHUNK)
    assert (dest / "model.safetensors").read_bytes() == WEIGHTS
    assert len(reads) == 3 and weight_downloads(hub) == 2


def test_a_digest_that_stays_wrong_is_an_error_after_five_downloads_of_two_reads(
    hub, hub_settings, tmp_path, monkeypatch
):
    populate(hub)
    hub.corrupt.add("model.safetensors")
    reads = damaged_reads(monkeypatch, 0)
    with pytest.raises(
        RuntimeError, match=r"sha256 differs from the published digest: model\.safetensors after 5 downloads"
    ):
        download(REPO, REVISION, tmp_path / "files", ["*.safetensors"], settings=hub_settings, chunk_bytes=ONE_CHUNK)
    assert weight_downloads(hub) == hub_module.DOWNLOAD_ATTEMPTS == 5
    assert len(reads) == 5 * hub_module.VERIFY_READS


def test_an_existing_file_with_a_wrong_digest_is_downloaded_before_use(hub, hub_settings, tmp_path):
    populate(hub)
    dest = tmp_path / "files"
    dest.mkdir()
    (dest / "model.safetensors").write_bytes(bytes(b ^ 1 for b in WEIGHTS))
    download(REPO, REVISION, dest, ["*.safetensors"], settings=hub_settings, chunk_bytes=ONE_CHUNK)
    assert (dest / "model.safetensors").read_bytes() == WEIGHTS
    assert weight_downloads(hub) == 1


def test_an_existing_file_that_reads_wrong_once_is_kept(hub, hub_settings, tmp_path, monkeypatch):
    populate(hub)
    dest = tmp_path / "files"
    download(REPO, REVISION, dest, ["*.safetensors"], settings=hub_settings, chunk_bytes=ONE_CHUNK)
    reads = damaged_reads(monkeypatch, 1)
    download(REPO, REVISION, dest, ["*.safetensors"], settings=hub_settings, chunk_bytes=ONE_CHUNK)
    assert len(reads) == 2 and weight_downloads(hub) == 1


def test_every_read_of_a_digest_starts_from_the_disk(tmp_path, monkeypatch):
    target = tmp_path / "weights.bin"
    target.write_bytes(WEIGHTS)
    events = []
    real = hub_module.sha256_file
    monkeypatch.setattr(hub_module, "drop_page_cache", lambda path: events.append("drop"))
    monkeypatch.setattr(hub_module, "sha256_file", lambda path: events.append("read") or WRONG)
    assert hub_module.digest_matches(target, hashlib.sha256(WEIGHTS).hexdigest()) is False
    assert events == ["drop", "read", "drop", "read"]
    monkeypatch.setattr(hub_module, "sha256_file", real)
    events.clear()
    assert hub_module.digest_matches(target, hashlib.sha256(WEIGHTS).hexdigest()) is True
    assert events == ["drop"]


def test_dropping_the_page_cache_flushes_the_file_and_advises_the_kernel(tmp_path, monkeypatch):
    target = tmp_path / "weights.bin"
    target.write_bytes(WEIGHTS)
    calls = []
    monkeypatch.setattr(hub_module.os, "fsync", lambda descriptor: calls.append(("fsync", descriptor)))
    monkeypatch.setattr(
        hub_module.os,
        "posix_fadvise",
        lambda descriptor, offset, length, advice: calls.append(("fadvise", descriptor, offset, length, advice)),
    )
    hub_module.drop_page_cache(target)
    assert [call[0] for call in calls] == ["fsync", "fadvise"]
    assert calls[0][1] == calls[1][1]
    assert calls[1][2:] == (0, 0, hub_module.os.POSIX_FADV_DONTNEED)
