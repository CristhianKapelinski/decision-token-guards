"""Download repository files from the Hugging Face Hub at a pinned revision, in parallel, with a checksum.

Each large file is fetched as HTTP byte ranges by a thread pool and verified against the SHA-256 the Hub
publishes for it (``lfs.oid``); a file that is already complete and matches is skipped, so an interrupted
download resumes. The revision is always a commit hash, never a branch, so the bytes are reproducible.
A wrong digest does not condemn a file at once: a fault in a memory module can damage only the copy of the file in the
page cache, so the cache is dropped and the file is read again from the disk (twice at most), and only a file that is
wrong on both reads is downloaded again, up to five downloads, before the error.
Standard library only, so it also runs inside the llama.cpp conversion image.
"""

from __future__ import annotations

import fnmatch
import hashlib
import logging
import os
import threading
import time
import urllib.parse
import urllib.request
from concurrent.futures import FIRST_EXCEPTION, ThreadPoolExecutor, wait
from pathlib import Path
from typing import Any

from dtguards.config import Settings
from dtguards.transport import USER_AGENT, get_json

logger = logging.getLogger(__name__)

DEFAULT_PATTERNS = ("*.json", "*.safetensors", "*.model", "*.jinja", "tokenizer*", "*.txt", "*.tiktoken", "*.py")
READ_BLOCK = 1 << 20
HASH_BLOCK = 1 << 24
RETRY_WAIT = 2.0
VERIFY_READS = 2  # reads of a file from the disk before its digest is called wrong
DOWNLOAD_ATTEMPTS = 5  # downloads of a file whose digest stays wrong, before the error
MODELS = "models"
DATASETS = "datasets"


def _headers(settings: Settings, extra: dict[str, str] | None = None) -> dict[str, str]:
    headers = {"User-Agent": USER_AGENT}
    if settings.hf_token:
        headers["Authorization"] = f"Bearer {settings.hf_token}"
    headers.update(extra or {})
    return headers


def sha256_file(path: str | Path) -> str:
    """Hex SHA-256 of a file, read in blocks."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(HASH_BLOCK), b""):
            digest.update(block)
    return digest.hexdigest()


def drop_page_cache(path: str | Path) -> None:
    """Flush a file to the disk and ask the kernel to forget its cached pages, so the next read comes from the disk.

    A fault in a memory module can flip bits of the cached copy of a file whose bytes on the disk are right.
    """
    descriptor = os.open(path, os.O_RDONLY)
    try:
        os.fsync(descriptor)
        if hasattr(os, "posix_fadvise"):
            os.posix_fadvise(descriptor, 0, 0, os.POSIX_FADV_DONTNEED)
    finally:
        os.close(descriptor)


def digest_matches(path: str | Path, expected: str) -> bool:
    """Whether the SHA-256 of the file is ``expected``, reading it from the disk at most ``VERIFY_READS`` times.

    The page cache is dropped before every read. A digest that is wrong once and right on the next read means that
    the copy in the cache was damaged, not the file, so the file is kept.
    """
    for read in range(1, VERIFY_READS + 1):
        drop_page_cache(path)
        actual = sha256_file(path)
        if actual == expected:
            return True
        logger.warning("sha256 of %s is %s, expected %s (read %d of %d)", path, actual, expected, read, VERIFY_READS)
    return False


def list_files(repo: str, revision: str, repo_type: str, settings: Settings) -> list[dict[str, Any]]:
    """Files of ``repo`` at ``revision`` (path, size and, for large files, the published digest)."""
    url = f"{settings.hf_endpoint}/api/{repo_type}/{repo}/tree/{revision}?recursive=1"
    return [entry for entry in get_json(url, headers=_headers(settings), timeout=120) if entry.get("type") == "file"]


def _fetch_range(
    url: str, dest: Path, start: int, end: int, counter: list[int], lock: threading.Lock, settings: Settings
) -> None:
    """Write bytes ``start..end`` of ``url`` into ``dest``, retrying with a growing wait."""
    for attempt in range(settings.download_retries):
        position = start
        try:
            request = urllib.request.Request(url, headers=_headers(settings, {"Range": f"bytes={start}-{end}"}))
            with urllib.request.urlopen(request, timeout=120) as reply, open(dest, "r+b") as handle:
                handle.seek(start)
                while block := reply.read(READ_BLOCK):
                    handle.write(block)
                    position += len(block)
                    with lock:
                        counter[0] += len(block)
            if position == end + 1:
                return
        except Exception as error:
            logger.debug("range %d-%d attempt %d failed: %s", start, end, attempt + 1, error)
        with lock:
            counter[0] -= position - start
        time.sleep(RETRY_WAIT * (attempt + 1))
    raise RuntimeError(f"range {start}-{end} of {url} failed")


class DigestMismatch(RuntimeError):
    """A downloaded file does not hash to the digest the Hub publishes for it."""


def _is_complete(dest: Path, entry: dict[str, Any]) -> bool:
    lfs = entry.get("lfs") or {}
    return (
        dest.exists() and dest.stat().st_size == entry.get("size", 0) and (not lfs or digest_matches(dest, lfs["oid"]))
    )


def _download_file(
    url: str, dest: Path, entry: dict[str, Any], counter: list[int], total: int, settings: Settings, chunk: int
) -> None:
    size = entry.get("size", 0)
    with open(dest, "wb") as handle:
        handle.truncate(size)
    if size:
        ranges = [(start, min(start + chunk, size) - 1) for start in range(0, size, chunk)]
        lock = threading.Lock()
        with ThreadPoolExecutor(max_workers=min(settings.download_threads, len(ranges))) as pool:
            pending = {pool.submit(_fetch_range, url, dest, s, e, counter, lock, settings) for s, e in ranges}
            try:
                while pending:
                    done, pending = wait(pending, timeout=settings.progress_interval, return_when=FIRST_EXCEPTION)
                    for future in done:
                        future.result()
                    logger.info("%d/%d MB", counter[0] >> 20, total >> 20)
            except BaseException:
                pool.shutdown(wait=False, cancel_futures=True)
                raise
    lfs = entry.get("lfs")
    if lfs and not digest_matches(dest, lfs["oid"]):
        raise DigestMismatch(f"sha256 differs from the published digest: {entry['path']}")


def _download_verified(
    url: str, dest: Path, entry: dict[str, Any], counter: list[int], total: int, settings: Settings, chunk: int
) -> None:
    """Download a file, and again when its digest is wrong, up to ``DOWNLOAD_ATTEMPTS`` downloads in all."""
    start = counter[0]
    for attempt in range(1, DOWNLOAD_ATTEMPTS + 1):
        try:
            _download_file(url, dest, entry, counter, total, settings, chunk)
            return
        except DigestMismatch as error:
            counter[0] = start
            logger.warning("%s (download %d of %d)", error, attempt, DOWNLOAD_ATTEMPTS)
            if attempt == DOWNLOAD_ATTEMPTS:
                raise DigestMismatch(f"{error} after {DOWNLOAD_ATTEMPTS} downloads") from error


def download(
    repo: str,
    revision: str,
    dest: str | Path,
    patterns: list[str] | tuple[str, ...] | None = None,
    *,
    repo_type: str = MODELS,
    settings: Settings | None = None,
    chunk_bytes: int | None = None,
) -> list[dict[str, Any]]:
    """Download the files of ``repo`` at ``revision`` whose name matches ``patterns`` (fnmatch) into ``dest``.

    Returns the file entries. Raises ``RuntimeError`` when a file cannot be fetched or its digest differs.
    """
    settings = settings or Settings.from_env()
    patterns = patterns or DEFAULT_PATTERNS
    chunk = chunk_bytes or settings.download_chunk_mb << 20
    entries = [
        entry
        for entry in list_files(repo, revision, repo_type, settings)
        if any(fnmatch.fnmatch(os.path.basename(entry["path"]), pattern) for pattern in patterns)
    ]
    total = sum(entry.get("size", 0) for entry in entries)
    counter = [0]
    prefix = f"{DATASETS}/" if repo_type == DATASETS else ""
    for entry in entries:
        target = Path(dest) / entry["path"]
        target.parent.mkdir(parents=True, exist_ok=True)
        if _is_complete(target, entry):
            counter[0] += entry.get("size", 0)
            continue
        url = f"{settings.hf_endpoint}/{prefix}{repo}/resolve/{revision}/{urllib.parse.quote(entry['path'])}"
        _download_verified(url, target, entry, counter, total, settings, chunk)
    logger.info("%d/%d MB", total >> 20, total >> 20)
    return entries


def fetch_url(url: str, dest: str | Path, *, timeout: float = 120.0) -> str:
    """Download one plain URL into ``dest`` and return its SHA-256."""
    Path(dest).parent.mkdir(parents=True, exist_ok=True)
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=timeout) as reply, open(dest, "wb") as handle:
        while block := reply.read(READ_BLOCK):
            handle.write(block)
    return sha256_file(dest)
