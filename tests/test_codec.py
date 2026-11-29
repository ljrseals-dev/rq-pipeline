"""Synthetic-data tests for the reference ternary codec."""
import numpy as np
import pytest

from pipeline import ternary_codec as tc


@pytest.mark.parametrize("n", [1, 4, 5, 7, 255, 256, 1001])
def test_pack_roundtrip_exact(n):
    rng = np.random.default_rng(n)
    trits = rng.integers(-1, 2, n).astype(np.int8)
    assert np.array_equal(tc.unpack_base3(tc.pack_base3(trits), n), trits)
    assert np.array_equal(tc.unpack_2bit(tc.pack_2bit(trits), n), trits)


def test_packed_sizes():
    t = np.zeros(1000, np.int8)
    assert tc.pack_base3(t).size == 200   # 1000/5
    assert tc.pack_2bit(t).size == 250    # 1000/4


def test_quantizer_outputs_ternary_and_exact_on_ternary_input():
    rng = np.random.default_rng(0)
    w = rng.normal(size=(8, 300)).astype(np.float32)
    trits, scales = tc.quantize_ternary(w, 256)
    assert set(np.unique(trits)) <= {-1, 0, 1} and scales.dtype == np.float16
    # No zeros: absmean scale == 0.5 exactly, so the round trip is exact.
    # (With zeros present the absmean scale shrinks, which is a property of the quantizer.)
    ideal = np.array([-0.5, 0.5] * 128, np.float32)
    t2, s2 = tc.quantize_ternary(ideal, 256)
    assert np.allclose(tc.dequantize(t2, s2, 256), ideal)
    zeros = np.array([-0.5, 0.0, 0.5] * 256, np.float32)
    t3, s3 = tc.quantize_ternary(zeros, 256)
    assert float(s3[0]) < 0.5  # documents the shrink


@pytest.mark.parametrize("scheme,expected_bpw", [("base3", 1.6), ("2bit", 2.0)])
def test_save_inflate_and_size(tmp_path, scheme, expected_bpw):
    rng = np.random.default_rng(1)
    tensors = {"a": rng.normal(size=(64, 256)).astype(np.float32), "b": rng.normal(size=(33,)).astype(np.float32)}
    stats = tc.save(tmp_path / "m.rqt", tensors, scheme, block=256)
    back = tc.inflate(tmp_path / "m.rqt")
    assert set(back) == {"a", "b"} and back["a"].shape == (64, 256) and back["b"].shape == (33,)
    # inflated values are exactly trit*scale, so each row-block takes only 3 distinct values
    trits, scales = tc.quantize_ternary(tensors["a"], 256)
    assert np.allclose(back["a"].ravel(), tc.dequantize(trits, scales, 256))
    # file is much smaller than dense fp32 and close to the scheme's bits/weight (+scale/header overhead)
    dense_bits = (64 * 256 + 33) * 32
    assert stats["file_bytes"] * 8 < dense_bits / 10
    assert expected_bpw < stats["bits_per_weight"] < expected_bpw + 0.25


def test_bad_inputs(tmp_path):
    (tmp_path / "x").write_bytes(b"NOPE" + b"\x00" * 10)
    with pytest.raises(ValueError):
        tc.inflate(tmp_path / "x")
    with pytest.raises(ValueError):
        tc.save(tmp_path / "y", {"a": np.zeros(4)}, scheme="nope")
    with pytest.raises(ValueError):
        tc.unpack_2bit(np.array([0b11], np.uint8), 1)
