#!/usr/bin/env python3
"""packing.py : D4 packing comparison. COMPUTED vs MEASURED, side by side.

Inputs (all produced by earlier scripts; nothing is assumed):
  results/ternary_histogram.json   from ternary_histogram_real.py
  results/licences.json            from d0_check.py  (repo sizes in bytes)
  results/bitnet_gguf_size.txt     from bench_bitnetcpp.sh  (optional, `ls -l` line)
Output:
  results/packing.json

Packing formats are lossless representations of the SAME ternary weights, so accuracy
does not change between them; only size (and decode cost, measured elsewhere) does.

Format definitions (from animated-waddle/docs/RESEARCH_NOTES.md, citing Spectra 1.1):
  TQ2: 256 weights -> 64 bytes + 2-byte fp16 scale          = 66*8/256   bits/weight
  TQ1: 5 trits per byte (3^5=243<=256); ceil(256/5)=52 bytes/block (+2B scale assumed)
The i2_s / tl1 <-> TQ2 / TQ1 mapping is NOT verified; this script does not assume it.
"""
import json, math, re, sys
from pathlib import Path

R = Path("results")   # overridden by --results-dir
BLOCK = 256


def load(name):
    p = R / name
    if not p.exists():
        return None
    return json.loads(p.read_text())


def entropy_bits(counts):
    t = sum(counts)
    return -sum((c / t) * math.log2(c / t) for c in counts if c) if t else None


def main():
    global R
    if "--results-dir" in sys.argv:
        R = Path(sys.argv[sys.argv.index("--results-dir") + 1])
    hist = load("ternary_histogram.json")
    if hist is None:
        sys.exit("BLOCKED: results/ternary_histogram.json missing. Run ternary_histogram_real.py first.")

    n = hist["ternary_weights"]
    c = hist["counts"]
    counts = [c["neg"], c["zero"], c["pos"]]
    h = entropy_bits(counts)

    bits = {
        "tq2_with_scale": (64 + 2) * 8 / BLOCK,
        "tq1_no_scale": math.ceil(BLOCK / 5) * 8 / BLOCK,
        "tq1_plus_2B_scale_ASSUMED": (math.ceil(BLOCK / 5) + 2) * 8 / BLOCK,
        "uniform_floor_log2_3": math.log2(3),
        "entropy_bound_measured": h,
    }
    computed = {k: {"bits_per_weight": v, "gb_ternary_only": n * v / 8 / 1e9} for k, v in bits.items()}

    non_ternary = hist.get("non_ternary", {})
    other_bytes = non_ternary.get("bytes_as_stored", 0)
    for k in computed:
        computed[k]["gb_incl_non_ternary_as_stored"] = (
            computed[k]["gb_ternary_only"] + other_bytes / 1e9)

    measured = {}
    lic = load("licences.json") or {}
    for key in ("bitnet", "bitnet_bf16", "bitnet_gguf", "qwen"):
        e = lic.get(key)
        if e and e.get("exists"):
            measured[key] = {"repo": e.get("repo"), "gb": e.get("total_gb"),
                             "source": "HF repo file sizes (d0_check.py)"}
    gg = R / "bitnet_gguf_size.txt"
    if gg.exists():
        m = re.search(r"\s(\d{6,})\s", gg.read_text())
        if m:
            measured["bitnet_gguf_local"] = {"gb": int(m.group(1)) / 1e9,
                                             "source": "ls -l of the GGUF actually benchmarked"}

    out = {
        "ternary_weights": n,
        "zero_fraction": hist.get("zero_fraction"),
        "entropy_bits_per_weight": h,
        "granularity_assumption": hist.get("granularity_assumption"),
        "computed": computed,
        "measured": measured,
        "notes": [
            "Computed figures use the histogram's ternary counts; measured figures are real files.",
            "Gaps between them come from non-ternary tensors, metadata, scales, and format overhead.",
            "Entropy-coded size is a bound, not an implementation: no coder was run.",
            "Do not claim a format 'wins' on speed from this file; it only reports size.",
        ],
        "source_histogram_cmdline": hist.get("cmdline"),
    }
    (R / "packing.json").write_text(json.dumps(out, indent=2))
    print(f"{'format':32s} {'bits/w':>8s} {'GB (ternary)':>13s}")
    for k, v in computed.items():
        print(f"{k:32s} {v['bits_per_weight']:8.3f} {v['gb_ternary_only']:13.3f}")
    for k, v in measured.items():
        print(f"MEASURED {k}: {v['gb']:.3f} GB ({v['source']})")
    print("wrote results/packing.json")


if __name__ == "__main__":
    main()
