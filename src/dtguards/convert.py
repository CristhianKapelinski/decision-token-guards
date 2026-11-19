"""Download the official weights of a model, convert them to GGUF and quantize them.

Steps, in the llama.cpp conversion image (it ships ``convert_hf_to_gguf.py`` and ``llama-quantize``):
download the checkpoint at a pinned revision (checksums verified by :mod:`dtguards.hub`), convert it to a
BF16 GGUF, quantize it to each requested type, record the SHA-256 and size of every GGUF in
``<name>.json``, and delete the downloaded checkpoint. The Hugging Face token, when the repository is gated,
comes from ``HF_TOKEN`` for the duration of the run and is not written anywhere.
"""

from __future__ import annotations

import json
import logging
import shutil
import subprocess
import sys
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from dtguards.config import Settings
from dtguards.hub import download, sha256_file

logger = logging.getLogger(__name__)

DEFAULT_QUANTS = ("Q8_0", "Q4_K_M")
BF16 = "BF16"


def convert_model(
    name: str,
    repo: str,
    revision: str,
    out_dir: Path,
    quants: Sequence[str] = DEFAULT_QUANTS,
    *,
    keep_bf16: bool = True,
    settings: Settings | None = None,
    downloader: Callable[..., Any] = download,
    run: Callable[..., Any] = subprocess.run,
) -> dict[str, Any]:
    """Produce ``<name>-BF16.gguf`` (unless ``keep_bf16`` is false) and one ``<name>-<quant>.gguf`` per quant.

    Returns the record also written to ``<out_dir>/<name>.json``: repository, revision, duration and, for
    each file, its name, size in bytes and SHA-256.
    """
    settings = settings or Settings.from_env()
    out_dir.mkdir(parents=True, exist_ok=True)
    total = 2 + len(quants)
    started = time.time()
    checkpoint = out_dir / f"hf-{name}"
    logger.info("1/%d downloading %s@%s", total, repo, revision)
    downloader(repo, revision, checkpoint, settings=settings)
    bf16 = out_dir / f"{name}-{BF16}.gguf"
    logger.info("2/%d converting to %s", total, BF16)
    run(
        [sys.executable, settings.convert_script, str(checkpoint), "--outtype", "bf16", "--outfile", str(bf16)],
        check=True,
    )
    files: dict[str, Path] = {}
    for step, quant in enumerate(quants, start=3):
        target = out_dir / f"{name}-{quant}.gguf"
        logger.info("%d/%d quantizing %s", step, total, quant)
        run([settings.quantize_bin, str(bf16), str(target), quant], check=True, stdout=subprocess.DEVNULL)
        files[quant] = target
    if keep_bf16:
        files[BF16] = bf16
    record = {
        "name": name,
        "repo": repo,
        "revision": revision,
        "seconds": round(time.time() - started),
        "files": {
            quant: {"file": path.name, "bytes": path.stat().st_size, "sha256": sha256_file(path)}
            for quant, path in files.items()
        },
    }
    if not keep_bf16:
        bf16.unlink()
    shutil.rmtree(checkpoint)
    (out_dir / f"{name}.json").write_text(json.dumps(record, indent=1), encoding="utf-8")
    logger.info("%d/%d done: %s", total, total, json.dumps(record))
    return record
