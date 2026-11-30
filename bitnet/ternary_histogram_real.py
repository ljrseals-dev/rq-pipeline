#!/usr/bin/env python3
"""Measure the real ternary histogram of BitNet b1.58 2B4T weights.

Purpose: replace the hypothetical zero-fraction figures with measured ones, and
compute (a) per-tensor and whole-model counts of -1/0/+1, (b) the Shannon
entropy bound, (c) reference packing sizes (TQ2, TQ1).

Reads the BF16 master weights (microsoft/bitnet-b1.58-2B-4T-bf16) and applies
the absmean ternarization the model card describes:
    scale = mean(|W|);  W_t = clip(round(W / scale), -1, 1)
Per-tensor scale is an ASSUMPTION about granularity; check the technical report.
Embeddings, lm_head and norms are reported separately, not ternarized.

Usage:
    pip install huggingface_hub safetensors torch numpy
    python ternary_histogram_real.py --out results/ternary_histogram.json
Only measured numbers are written. Nothing is estimated.
"""
import argparse, json, math, sys, time
from pathlib import Path

import numpy as np
import torch
from huggingface_hub import snapshot_download
from safetensors import safe_open

REPO = "microsoft/bitnet-b1.58-2B-4T-bf16"
# Tensors kept in higher precision (reported separately, not ternarized).
SKIP_SUBSTR = ("embed", "lm_head", "norm", "layernorm")


def is_ternary_target(name: str, t) -> bool:
    lname = name.lower()
    if any(s in lname for s in SKIP_SUBSTR):
        return False
    return t.ndim == 2  # linear weight matrices only


def entropy_bits(counts):
    total = sum(counts)
    if total == 0:
        return 0.0
    return -sum((c / total) * math.log2(c / total) for c in counts if c)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default=REPO)
    ap.add_argument("--out", default="results/ternary_histogram.json")
    ap.add_argument("--revision", default=None, help="pin a commit for reproducibility")
    args = ap.parse_args()

    t0 = time.time()
    local = snapshot_download(args.repo, revision=args.revision,
                              allow_patterns=["*.safetensors", "*.json"])
    files = sorted(Path(local).glob("*.safetensors"))
    if not files:
        sys.exit("BLOCKED: no .safetensors files found in " + local)

    per_tensor = {}
    totals = np.zeros(3, dtype=np.int64)  # counts of -1, 0, +1
    n_ternary_weights = 0
    n_other_params = 0
    other_bytes = 0

    for f in files:
        with safe_open(str(f), framework="pt") as sf:
            for name in sf.keys():
                t = sf.get_tensor(name)
                if is_ternary_target(name, t):
                    w = t.float()
                    scale = w.abs().mean().clamp(min=1e-8)
                    q = torch.clamp(torch.round(w / scale), -1, 1).to(torch.int8)
                    c = [int((q == v).sum()) for v in (-1, 0, 1)]
                    per_tensor[name] = {
                        "shape": list(t.shape), "neg": c[0], "zero": c[1], "pos": c[2],
                        "zero_frac": c[1] / sum(c), "entropy_bits": entropy_bits(c),
                    }
                    totals += np.array(c, dtype=np.int64)
                    n_ternary_weights += int(q.numel())
                else:
                    n_other_params += int(t.numel())
                    other_bytes += int(t.numel()) * t.element_size()

    c = [int(x) for x in totals]
    n = n_ternary_weights
    block = 256
    tq2_bits = (64 + 2) * 8 / block
    tq1_bits = math.ceil(block / 5) * 8 / block
    result = {
        "repo": args.repo,
        "revision": args.revision,
        "granularity_assumption": "per-tensor absmean scale",
        "ternary_weights": n,
        "counts": {"neg": c[0], "zero": c[1], "pos": c[2]},
        "zero_fraction": c[1] / n if n else None,
        "entropy_bits_per_weight": entropy_bits(c),
        "uniform_floor_bits": math.log2(3),
        "tq2_bits_per_weight": tq2_bits,
        "tq1_bits_per_weight": tq1_bits,
        "est_gb": {
            "entropy_coded": n * entropy_bits(c) / 8 / 1e9,
            "tq1": n * tq1_bits / 8 / 1e9,
            "tq2": n * tq2_bits / 8 / 1e9,
        },
        "non_ternary": {"params": n_other_params, "bytes_as_stored": other_bytes},
        "per_tensor": per_tensor,
        "wall_time_s": time.time() - t0,
        "cmdline": " ".join(sys.argv),
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2))
    print(f"ternary weights: {n:,}")
    print(f"zero fraction:   {result['zero_fraction']:.4f}")
    print(f"entropy bound:   {result['entropy_bits_per_weight']:.4f} bits/weight "
          f"(uniform floor {math.log2(3):.4f})")
    print(f"TQ1 {tq1_bits:.3f} / TQ2 {tq2_bits:.3f} bits/weight")
    print("wrote", out)


if __name__ == "__main__":
    main()
