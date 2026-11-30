#!/usr/bin/env python3
"""ab_quantizer.py : OPTIONAL D0 sanity check. Quantizer A/B on SYNTHETIC tensors only.
No model weights, no LLM accuracy. Reconstruction error on random matrices does NOT predict GSM8K.

A = Realm-Quant ternary: per-output-channel scale, magnitude threshold (threshold_ratio).
    Source: ljrseals-dev/realm-quant, src/realm_quant/quantization.py (_ternarize, pack_2bit).
B = absmean block ternary, block=256 (BitNet b1.58 style), 2-bit and base-3 packings.
    Source: animated-waddle extras/ternary_codec.py.

Both functions are COPIED below (numpy only), so this file runs standalone. If upstream changes,
re-copy them; this file is a snapshot, and it records that in its output.

Usage:  python ab_quantizer.py [--out results/ab_quantizer.json]
"""
import argparse, json
from pathlib import Path
import numpy as np

SNAPSHOT = {"A": "realm-quant src/realm_quant/quantization.py blob 182d94cf4feb",
            "B": "animated-waddle extras/ternary_codec.py blob 0a00c5f7c38f"}


def pack_2bit_rq(codes):
    v = np.asarray(codes, dtype=np.uint8).reshape(-1)
    g = np.pad(v, (0, (-v.size) % 4)).reshape(-1, 4)
    return (g[:, 0] | (g[:, 1] << 2) | (g[:, 2] << 4) | (g[:, 3] << 6)).astype(np.uint8)


def ternarize_rq(array, threshold_ratio, axis=0):
    w = np.asarray(array, dtype=np.float32)
    if w.ndim < 2:
        raise ValueError("ternary weight tensors must have rank >= 2")
    moved = np.moveaxis(w, axis, 0)
    rows = moved.reshape(moved.shape[0], -1)
    mags = np.abs(rows)
    thr = mags.mean(axis=1, keepdims=True) * threshold_ratio
    active = (mags >= thr) & (mags > 0)
    counts = active.sum(axis=1, keepdims=True)
    scales = np.divide((mags * active).sum(axis=1, keepdims=True), counts,
                       out=np.zeros((rows.shape[0], 1), dtype=np.float32), where=counts != 0)
    sym = np.zeros(rows.shape, dtype=np.uint8)
    sym[(rows > 0) & active] = 1
    sym[(rows < 0) & active] = 2
    rec = np.where(sym == 1, scales, np.where(sym == 2, -scales, 0.0))
    return (np.moveaxis(sym.reshape(moved.shape), 0, axis), scales.reshape(-1),
            np.moveaxis(rec.reshape(moved.shape), 0, axis))


def quantize_absmean(w, block=256):
    flat = np.asarray(w, dtype=np.float32).ravel()
    n = flat.size
    p = np.concatenate([flat, np.zeros((-n) % block, np.float32)]).reshape(-1, block)
    s = np.abs(p).mean(axis=1, keepdims=True)
    s = np.where(s == 0, 1.0, s).astype(np.float16)
    q = np.clip(np.rint(p / s.astype(np.float32)), -1, 1).astype(np.int8)
    return q.ravel()[:n], s.ravel()


def dequant_absmean(trits, scales, block=256):
    n = trits.size
    t = np.concatenate([trits.astype(np.float32), np.zeros((-n) % block, np.float32)]).reshape(-1, block)
    return (t * scales.astype(np.float32)[:, None]).ravel()[:n]


def pack_base3(t):
    t = np.asarray(t, np.int16) + 1
    t = np.concatenate([t, np.ones((-t.size) % 5, np.int16)]).reshape(-1, 5)
    return (t * (3 ** np.arange(5))).sum(axis=1).astype(np.uint8)


def pack_2bit_b(t):
    t = (np.asarray(t, np.int16) + 1).astype(np.uint8)
    g = np.concatenate([t, np.ones((-t.size) % 4, np.uint8)]).reshape(-1, 4)
    return (g[:, 0] | (g[:, 1] << 2) | (g[:, 2] << 4) | (g[:, 3] << 6)).astype(np.uint8)


def rel_err(w, r):
    return float(np.linalg.norm(w - r) / np.linalg.norm(w))


def run(shape=(1024, 1024), seed=0):
    rng = np.random.default_rng(seed)
    data = {"gaussian": rng.normal(size=shape).astype(np.float32),
            "student_t_df3": rng.standard_t(3, size=shape).astype(np.float32)}
    rows = []
    for dn, w in data.items():
        n = w.size
        for tr in (0.5, 0.7, 1.0):
            sym, sc, rec = ternarize_rq(w, tr, 0)
            rows.append({"data": dn, "method": f"realm_quant thr={tr}", "rel_err": rel_err(w, rec),
                         "nonzero_fraction": float(np.count_nonzero(sym) / n),
                         "bits_per_weight": (pack_2bit_rq(sym).nbytes + sc.astype(np.float32).nbytes) * 8 / n})
        t, sc = quantize_absmean(w, 256)
        rec = dequant_absmean(t, sc, 256).reshape(shape)
        for name, pk in (("2bit", pack_2bit_b), ("base3", pack_base3)):
            rows.append({"data": dn, "method": f"absmean block256 ({name})", "rel_err": rel_err(w, rec),
                         "nonzero_fraction": float(np.count_nonzero(t) / n),
                         "bits_per_weight": (pk(t).nbytes + sc.nbytes) * 8 / n})
    return rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/ab_quantizer.json")
    a = ap.parse_args()
    out = {"note": "synthetic tensors only; not LLM accuracy; reconstruction error does not predict GSM8K",
           "shape": [1024, 1024], "snapshot_of": SNAPSHOT, "rows": run()}
    dest = Path(a.out)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(out, indent=2))
    for r in out["rows"]:
        print(f'{r["data"]:14s} {r["method"]:28s} rel_err={r["rel_err"]:.3f} '
              f'nz={r["nonzero_fraction"]:.2f} bpw={r["bits_per_weight"]:.3f}')
