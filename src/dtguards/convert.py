"""Download the official weights of a model, convert them to GGUF and quantize them.

Steps, in the llama.cpp conversion image (it ships ``convert_hf_to_gguf.py``, ``gguf-py`` and ``llama-quantize``):
download the checkpoint at a pinned revision (checksums verified by :mod:`dtguards.hub`), convert it to a
BF16 GGUF, read the file back and reject it when a weight is not finite or is above ``DTG_MAX_WEIGHT`` in
magnitude (see :mod:`dtguards.gguf_values`), quantize it to each requested type (none for a GPU that measures
only the 16-bit weights), record the SHA-256 and size of every GGUF in ``<name>.json``, and delete the
downloaded checkpoint. The Hugging Face token, when the repository is gated, comes from ``HF_TOKEN`` for the
duration of the run and is not written anywhere.

The converter interpreter (``DTG_CONVERT_PYTHON``, default: the running one) and the quantizer
(``DTG_QUANTIZE_BIN``) are commands, each a path, a wrapper script or a command with arguments, so a machine
without containers can run both through the dynamic loader and the libraries of the conversion image.

Methodological decision: the check sits between the conversion and the quantization because a bad conversion
would otherwise be copied into every precision. A bad file is converted once more, since the fault comes from
the machine and not from the weights; a second bad file stops the run with the tensors named, and the file is
deleted so that no queue can pick it up.
"""

from __future__ import annotations

import json
import logging
import shlex
import shutil
import subprocess
import sys
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from dtguards.config import Settings
from dtguards.gguf_values import BadValue, find_bad_values
from dtguards.hub import download, sha256_file

logger = logging.getLogger(__name__)

DEFAULT_QUANTS = ("Q8_0", "Q4_K_M")
BF16 = "BF16"
NO_QUANTS = "-"
CONVERSION_ATTEMPTS = 2


class ConvertedWeightsError(RuntimeError):
    """The converted GGUF holds weights that cannot be real in every conversion attempt."""

    def __init__(self, path: Path, attempts: int, bad: Sequence[BadValue]) -> None:
        listing = "; ".join(str(item) for item in bad)
        super().__init__(
            f"{path.name} still has weights that are not finite or above the magnitude limit after {attempts} "
            f"conversions: {listing}"
        )
        self.bad = list(bad)


def parse_quants(text: str) -> tuple[str, ...]:
    """The quantization types of a comma-separated list; ``-`` (or nothing) means none: the 16-bit file only."""
    return tuple(part for part in (item.strip() for item in text.split(",")) if part and part != NO_QUANTS)


def _weight_check(settings: Settings) -> Callable[[Path], Sequence[BadValue]]:
    """The read-back check with the magnitude limit and ``gguf-py`` folder of ``settings``."""

    def check(path: Path) -> Sequence[BadValue]:
        return find_bad_values(path, settings.max_weight, gguf_py=settings.gguf_py)

    return check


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
    read_back: Callable[[Path], Sequence[BadValue]] | None = None,
) -> dict[str, Any]:
    """Produce ``<name>-BF16.gguf`` (unless ``keep_bf16`` is false) and one ``<name>-<quant>.gguf`` per quant.

    An empty ``quants`` makes the 16-bit file only, for a GPU that measures just the 16-bit weights; dropping
    the 16-bit file as well leaves nothing to produce and is a ``ValueError``.

    The BF16 file is read back by ``read_back`` (default: :func:`dtguards.gguf_values.find_bad_values` with the
    limits of ``settings``) and converted again once when it holds bad weights; a second failure raises
    :class:`ConvertedWeightsError`.

    Returns the record also written to ``<out_dir>/<name>.json``: repository, revision, duration and, for
    each file, its name, size in bytes and SHA-256.
    """
    if not quants and not keep_bf16:
        raise ValueError("nothing to produce: no quantization type was requested and the BF16 file is dropped")
    settings = settings or Settings.from_env()
    check = read_back or _weight_check(settings)
    converter = shlex.split(settings.convert_python) if settings.convert_python else [sys.executable]
    quantizer = shlex.split(settings.quantize_bin)
    out_dir.mkdir(parents=True, exist_ok=True)
    total = 2 + len(quants)
    started = time.time()
    checkpoint = out_dir / f"hf-{name}"
    logger.info("1/%d downloading %s@%s", total, repo, revision)
    downloader(repo, revision, checkpoint, settings=settings)
    bf16 = out_dir / f"{name}-{BF16}.gguf"
    for attempt in range(1, CONVERSION_ATTEMPTS + 1):
        logger.info("2/%d converting to %s and checking the weights (attempt %d)", total, BF16, attempt)
        run(
            [*converter, settings.convert_script, str(checkpoint), "--outtype", "bf16", "--outfile", str(bf16)],
            check=True,
        )
        bad = check(bf16)
        if not bad:
            break
        logger.warning("attempt %d: bad weights in %s: %s", attempt, bf16.name, "; ".join(map(str, bad)))
    else:
        bf16.unlink(missing_ok=True)
        raise ConvertedWeightsError(bf16, CONVERSION_ATTEMPTS, bad)
    files: dict[str, Path] = {}
    for step, quant in enumerate(quants, start=3):
        target = out_dir / f"{name}-{quant}.gguf"
        logger.info("%d/%d quantizing %s", step, total, quant)
        run([*quantizer, str(bf16), str(target), quant], check=True, stdout=subprocess.DEVNULL)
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
