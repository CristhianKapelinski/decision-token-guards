"""Read a 16-bit GGUF back and find the weights that cannot be real.

Methodological decision: a conversion that flips one exponent bit turns a weight of about 0.1 into about 1e37,
and every quantized file made from that GGUF carries the damage into all precisions, so the measurements of
that model would be wrong without any error being raised. After the conversion the file is read back with
``gguf-py`` and every tensor stored as F32, F16 or BF16 is scanned: a value that is not finite, or whose
magnitude is above ``DTG_MAX_WEIGHT`` (default 1e6, far above any weight of a trained model), makes the file
invalid. Quantized tensors are not scanned; they are produced from the checked file.

Reading a GGUF needs ``numpy`` and ``gguf-py``. The conversion image ships both (``DTG_GGUF_PY`` names the
folder, ``/app/gguf-py`` by default); elsewhere install the ``gguf`` extra.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

DEFAULT_MAX_REPORTED = 5
CHUNK_ELEMENTS = 1 << 24
FLOAT_TYPES = ("F32", "F16", "BF16")


@dataclass(frozen=True)
class BadValue:
    """The first weight of a tensor that is not finite or is larger than the limit in magnitude."""

    tensor: str
    index: int
    value: float

    def __str__(self) -> str:
        return f"{self.tensor}[{self.index}] = {self.value:g}"


def _load_modules(gguf_py: str | None) -> tuple[Any, Any]:
    """``numpy`` and ``gguf``; the ``gguf-py`` folder of the llama.cpp checkout, when it exists, is preferred."""
    if gguf_py and Path(gguf_py).is_dir() and gguf_py not in sys.path:
        sys.path.insert(0, gguf_py)
    try:
        import gguf
        import numpy
    except ImportError as error:
        raise RuntimeError(
            f"reading a GGUF back needs numpy and gguf-py ({error}); run in the llama.cpp conversion image, "
            "set DTG_GGUF_PY to its gguf-py folder, or install the gguf extra"
        ) from error
    return numpy, gguf


def find_bad_values(
    path: Path,
    limit: float,
    *,
    max_reported: int = DEFAULT_MAX_REPORTED,
    gguf_py: str | None = None,
) -> list[BadValue]:
    """Up to ``max_reported`` tensors of the GGUF at ``path`` that hold a non-finite value or one above ``limit``.

    Tensors are scanned in chunks, so the memory used does not depend on the size of the model. An empty list
    means the file is clean.
    """
    numpy, gguf = _load_modules(gguf_py)
    types = gguf.GGMLQuantizationType
    scanned = {getattr(types, name) for name in FLOAT_TYPES}
    found: list[BadValue] = []
    for tensor in gguf.GGUFReader(str(path)).tensors:
        if tensor.tensor_type not in scanned:
            continue
        raw = numpy.asarray(tensor.data).reshape(-1)
        bfloat16 = tensor.tensor_type == types.BF16
        if bfloat16:  # gguf-py hands BF16 over as bytes
            raw = raw.view(numpy.uint16)
        for start in range(0, raw.size, CHUNK_ELEMENTS):
            chunk = raw[start : start + CHUNK_ELEMENTS]
            values = (chunk.astype(numpy.uint32) << 16).view(numpy.float32) if bfloat16 else chunk.astype(numpy.float32)
            bad = ~numpy.isfinite(values) | (numpy.abs(values) > limit)
            if bad.any():
                offset = int(numpy.argmax(bad))
                found.append(BadValue(tensor.name, start + offset, float(values[offset])))
                break
        if len(found) >= max_reported:
            break
    return found
