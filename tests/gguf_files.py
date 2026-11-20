"""Write tiny GGUF files with gguf-py for the tests that read weights back."""

import numpy as np
from gguf import GGUFWriter


def bf16_bytes(values):
    """The bytes of ``values`` as BF16, the top half of each float32."""
    return (np.asarray(values, dtype=np.float32).view(np.uint32) >> 16).astype(np.uint16).view(np.uint8)


def write_gguf(path, tensors):
    """Write ``tensors`` (name to array, or to ``(bytes, GGML type)`` for raw types) as a GGUF file."""
    writer = GGUFWriter(str(path), "llama")
    for name, data in tensors.items():
        if isinstance(data, tuple):
            writer.add_tensor(name, data[0], raw_dtype=data[1])
        else:
            writer.add_tensor(name, data)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    return path
