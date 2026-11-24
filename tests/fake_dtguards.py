"""A stand-in for the ``dtguards`` command for the queue scripts.

``convert`` writes the GGUF files a real conversion would leave (empty of weights), without downloading
anything, and appends what it was called with to the file named by ``FAKE_CONVERT_LOG``; ``download`` writes one
file for each file name it is given and logs the call to ``FAKE_DOWNLOAD_LOG``; every other command is the real one.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

from dtguards.cli import main


def convert(argv: list[str]) -> int:
    name, out_dir = argv[0], argv[3]
    options = argv[4:]
    quants = options[options.index("--quants") + 1] if "--quants" in options else "Q8_0,Q4_K_M"
    kinds = [quant for quant in quants.split(",") if quant and quant != "-"]
    if "--drop-bf16" not in options:
        kinds.append("BF16")
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    for kind in kinds:
        (Path(out_dir) / f"{name}-{kind}.gguf").write_bytes(b"weights")
    call = {"argv": argv, "python": os.environ.get("DTG_CONVERT_PYTHON"), "token": os.environ.get("HF_TOKEN")}
    with open(os.environ["FAKE_CONVERT_LOG"], "a", encoding="utf-8") as log:
        log.write(json.dumps(call) + "\n")
    return 0


def download(argv: list[str]) -> int:
    """``download REPO REVISION DEST FILE...``: the files hold the same bytes as the converted ones."""
    destination = Path(argv[2])
    destination.mkdir(parents=True, exist_ok=True)
    for name in argv[3:]:
        (destination / name).write_bytes(b"weights")
    with open(os.environ["FAKE_DOWNLOAD_LOG"], "a", encoding="utf-8") as log:
        log.write(json.dumps({"argv": argv}) + "\n")
    return 0


if __name__ == "__main__":
    arguments = sys.argv[1:]
    if arguments[:1] == ["convert"]:
        sys.exit(convert(arguments[1:]))
    sys.exit(download(arguments[1:]) if arguments[:1] == ["download"] else main(arguments))
