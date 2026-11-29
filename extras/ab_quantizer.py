"""D0 quantizer-only A/B on SYNTHETIC tensors (no model weights, no LLM accuracy).

A = Realm-Quant ternary (vendor/realm-quant, per-output-channel, threshold_ratio)
B = this repo's absmean block ternary (pipeline.ternary_codec, block=256)
Only numpy is needed: realm_quant.quantization imports onnx lazily.

Synthetic Gaussian and heavy-tailed (Student-t, df=3) matrices are a weak proxy for real LLM
weights. Treat results as a sanity check of the two quantizers, not a model-quality result.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "vendor" / "realm-quant" / "src"))

from pipeline import ternary_codec as tc  # noqa: E402
from realm_quant.quantization import _ternarize, pack_2bit  # noqa: E402


def rel_err(w, r):
    return float(np.linalg.norm(w - r) / np.linalg.norm(w))


def run(shape=(1024, 1024), seed=0):
    rng = np.random.default_rng(seed)
    data = {
        "gaussian": rng.normal(size=shape).astype(np.float32),
        "student_t_df3": rng.standard_t(3, size=shape).astype(np.float32),
    }
    rows = []
    for dname, w in data.items():
        n = w.size
        for tr in (0.5, 0.7, 1.0):
            sym, scales, rec = _ternarize(w, tr, 0)
            packed = pack_2bit(sym)
            rows.append({"data": dname, "method": f"realm_quant thr={tr}", "rel_err": rel_err(w, rec),
                         "nonzero_fraction": float(np.count_nonzero(sym) / n),
                         "bits_per_weight": (packed.nbytes + scales.astype(np.float32).nbytes) * 8 / n})
        trits, scales = tc.quantize_ternary(w, 256)
        rec = tc.dequantize(trits, scales, 256).reshape(shape)
        for scheme, packer in (("2bit", tc.pack_2bit), ("base3", tc.pack_base3)):
            rows.append({"data": dname, "method": f"absmean block256 ({scheme})", "rel_err": rel_err(w, rec),
                         "nonzero_fraction": float(np.count_nonzero(trits) / n),
                         "bits_per_weight": (packer(trits).nbytes + scales.nbytes) * 8 / n})
    return rows


if __name__ == "__main__":
    out = {"note": "synthetic tensors only; not LLM accuracy", "shape": [1024, 1024], "rows": run()}
    dest = ROOT / "results" / "ab_quantizer.json"
    dest.parent.mkdir(exist_ok=True)
    dest.write_text(json.dumps(out, indent=2))
    for r in out["rows"]:
        print(f'{r["data"]:14s} {r["method"]:28s} rel_err={r["rel_err"]:.3f} nz={r["nonzero_fraction"]:.2f} bpw={r["bits_per_weight"]:.3f}')
