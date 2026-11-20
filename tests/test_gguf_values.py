"""The read-back check on tiny GGUF files written with gguf-py: no network, GPU or container."""

import sys

import numpy as np
import pytest
from gguf import GGMLQuantizationType

from dtguards import gguf_values
from dtguards.gguf_values import BadValue, find_bad_values
from gguf_files import bf16_bytes, write_gguf

LIMIT = 1e6
Q8_0_BLOCK = np.full(34, 255, dtype=np.uint8)  # one block whose scale reads as NaN: quantized tensors are not scanned


def clean_tensors():
    return {
        "token_embd.weight": np.array([0.1, -0.2, 0.3, 1.5], dtype=np.float32),
        "blk.0.attn_q.weight": np.array([0.01, -0.02, 65000.0], dtype=np.float16),
        "blk.0.ffn_up.weight": (bf16_bytes([0.5, -0.25, 3.0, 100.0]), GGMLQuantizationType.BF16),
        "blk.0.attn_k.weight": (Q8_0_BLOCK, GGMLQuantizationType.Q8_0),
    }


def test_a_clean_file_has_no_bad_values(tmp_path):
    path = write_gguf(tmp_path / "clean.gguf", clean_tensors())
    assert find_bad_values(path, LIMIT) == []


def test_a_flipped_exponent_bit_is_found_with_its_tensor_and_position(tmp_path):
    tensors = clean_tensors()
    tensors["token_embd.weight"] = np.array([0.1, -0.2, 1e37, 1.5], dtype=np.float32)
    path = write_gguf(tmp_path / "bad.gguf", tensors)
    bad = find_bad_values(path, LIMIT)
    assert bad == [BadValue("token_embd.weight", 2, float(np.float32(1e37)))]
    assert str(bad[0]) == "token_embd.weight[2] = 1e+37"


@pytest.mark.parametrize(
    ("name", "data"),
    [
        ("f32_nan", np.array([0.0, np.nan], dtype=np.float32)),
        ("f32_inf", np.array([-np.inf, 0.0], dtype=np.float32)),
        ("f16_inf", np.array([0.1, 0.2, np.inf], dtype=np.float16)),
        ("bf16_huge", (bf16_bytes([0.1, 0.2, 1e37]), GGMLQuantizationType.BF16)),
        ("bf16_nan", (bf16_bytes([np.nan, 0.2, 0.3]), GGMLQuantizationType.BF16)),
    ],
)
def test_every_16_bit_type_is_scanned(tmp_path, name, data):
    path = write_gguf(tmp_path / "t.gguf", {"ok": np.zeros(4, dtype=np.float32), name: data})
    bad = find_bad_values(path, LIMIT)
    assert [item.tensor for item in bad] == [name]
    assert not np.isfinite(bad[0].value) or abs(bad[0].value) > LIMIT


def test_the_limit_is_the_magnitude_not_only_finiteness(tmp_path):
    path = write_gguf(tmp_path / "t.gguf", {"w": np.array([0.1, 5.0], dtype=np.float32)})
    assert find_bad_values(path, LIMIT) == []
    assert find_bad_values(path, 1.0) == [BadValue("w", 1, 5.0)]


def test_one_value_is_reported_per_tensor_and_the_report_is_capped(tmp_path):
    tensors = {f"t{k}": np.array([0.0, 1e37, 2e37], dtype=np.float32) for k in range(4)}
    path = write_gguf(tmp_path / "t.gguf", tensors)
    assert [item.index for item in find_bad_values(path, LIMIT)] == [1, 1, 1, 1]
    assert [item.tensor for item in find_bad_values(path, LIMIT, max_reported=2)] == ["t0", "t1"]


def test_a_bad_value_in_a_later_chunk_keeps_its_position_in_the_tensor(tmp_path, monkeypatch):
    monkeypatch.setattr(gguf_values, "CHUNK_ELEMENTS", 4)
    values = np.zeros(11, dtype=np.float32)
    values[9] = 1e37
    path = write_gguf(
        tmp_path / "t.gguf", {"w": values, "v": (bf16_bytes([0.0] * 7 + [1e37]), GGMLQuantizationType.BF16)}
    )
    assert [(item.tensor, item.index) for item in find_bad_values(path, LIMIT)] == [("w", 9), ("v", 7)]


def test_missing_libraries_are_reported_with_a_remedy(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "gguf", None)
    with pytest.raises(RuntimeError, match=r"needs numpy and gguf-py.*DTG_GGUF_PY"):
        find_bad_values(tmp_path / "t.gguf", LIMIT)
