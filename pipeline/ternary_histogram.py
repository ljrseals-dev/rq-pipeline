"""D0.3: histogram of stored ternary integers.

Works on a dict {layer_name: integer ndarray} that the caller extracts from a
real Realm-Quant checkpoint. Reports values outside {-1, 0, +1} instead of
hiding them, and compares empirical entropy to on-disk bits per weight.
"""
from __future__ import annotations

import math
from typing import Mapping

import numpy as np


def reference_bits() -> dict:
    """Published reference packings (Spectra 1.1, arXiv 2506.23025) to compare against D0.3.

    Ideal ternary entropy ceiling log2(3); base-3 packing of 5 trits/byte; 2-bit packing with a
    2-byte fp16 scale per 256-weight block. Whole-checkpoint figures run higher if embeddings,
    lm_head or norms are kept in higher precision.
    """
    return {
        "log2_3": math.log2(3),
        "base3_5_trits_per_byte": 8 / 5,
        "two_bit_block256_fp16_scale": (64 + 2) * 8 / 256,
    }


def layer_histogram(arr: np.ndarray) -> dict:
    a = np.asarray(arr)
    total = int(a.size)
    neg, zero, pos = (int((a == v).sum()) for v in (-1, 0, 1))
    outside = total - neg - zero - pos
    counts = [c for c in (neg, zero, pos) if c > 0]
    entropy = -sum((c / total) * math.log2(c / total) for c in counts) if total else 0.0
    return {
        "n": total,
        "minus1": neg,
        "zero": zero,
        "plus1": pos,
        "outside_ternary": outside,
        "zero_fraction": zero / total if total else 0.0,
        "entropy_bits_per_weight": entropy,
    }


def histogram(tensors: Mapping[str, np.ndarray], on_disk_bytes: int | None = None) -> dict:
    layers = {name: layer_histogram(t) for name, t in tensors.items()}
    n = sum(v["n"] for v in layers.values())
    agg = {k: sum(v[k] for v in layers.values()) for k in ("minus1", "zero", "plus1", "outside_ternary")}
    probs = [c / n for c in (agg["minus1"], agg["zero"], agg["plus1"]) if c > 0 and n]
    entropy = -sum(p * math.log2(p) for p in probs) if n else 0.0
    return {
        "layers": layers,
        "total_weights": n,
        **agg,
        "all_values_ternary": agg["outside_ternary"] == 0,
        "empirical_entropy_bits_per_weight": entropy,
        "on_disk_bits_per_weight": (on_disk_bytes * 8 / n) if (on_disk_bytes is not None and n) else None,
        "note": "on_disk_bits_per_weight includes scales/metadata if on_disk_bytes covers the whole checkpoint",
    }
