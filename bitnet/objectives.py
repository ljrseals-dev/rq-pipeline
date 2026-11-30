#!/usr/bin/env python3
"""objectives.py : D6 score, ranking and Pareto view.

score = gsm8k_accuracy / (model_size_gb + llmlingua_overhead_gb + 1e-6)

Inputs:
  results/baseline_<tag>_rate<r>[_bert|_xlmr].json   from baseline.py
  results/licences.json                              from d0_check.py (sizes)
  results/packing.json                               optional, for BitNet size choice
Output:
  results/ranking.json   (all points, sorted by score, plus the Pareto frontier)

Rules enforced here (from MASTER_PROMPT_v5):
  * A model whose uncompressed (rate 1.0) accuracy is below --min-baseline is NOT ranked.
  * Differences smaller than 2*sqrt(se_a^2 + se_b^2) are flagged as not distinguishable.
  * Missing size data is an error, never a silent default.
  * The model-size choice is explicit via --size-source; it is never guessed.
"""
import argparse, json, math, sys
from pathlib import Path

R = Path("results")
LINGUA_KEYS = {"bert": "llmlingua_1", "xlmr": "llmlingua_0"}   # index order in d0_check.py


def load(p):
    return json.loads(Path(p).read_text())


def lingua_gb(lic, short):
    e = lic.get(LINGUA_KEYS[short])
    if not e or not e.get("exists"):
        raise SystemExit(f"BLOCKED: no size for LLMLingua model '{short}' in licences.json")
    return e["total_gb"]


def model_gb(tag, size_source, lic, packing):
    """size_source examples: hf:bitnet | hf:bitnet_gguf | hf:qwen | packing:tq1 | gguf_local"""
    kind, _, key = size_source.partition(":")
    if kind == "hf":
        e = lic.get(key)
        if not e or not e.get("exists"):
            raise SystemExit(f"BLOCKED: no HF size for '{key}' in licences.json")
        return e["total_gb"], f"HF repo size ({key})"
    if kind == "gguf_local":
        m = (packing or {}).get("measured", {}).get("bitnet_gguf_local")
        if not m:
            raise SystemExit("BLOCKED: no local GGUF size; run bench_bitnetcpp.sh and packing.py")
        return m["gb"], "local GGUF file"
    if kind == "packing":
        c = (packing or {}).get("computed", {}).get(key)
        if not c:
            raise SystemExit(f"BLOCKED: packing.json has no computed entry '{key}'")
        return c["gb_incl_non_ternary_as_stored"], f"computed {key} + non-ternary as stored"
    raise SystemExit(f"BLOCKED: unknown --size-source '{size_source}'")


def pareto(points):
    """Maximize accuracy, minimize total size."""
    front = []
    for p in points:
        dominated = any(
            q is not p and q["acc"] >= p["acc"] and q["total_gb"] <= p["total_gb"]
            and (q["acc"] > p["acc"] or q["total_gb"] < p["total_gb"])
            for q in points)
        if not dominated:
            front.append(p)
    return sorted(front, key=lambda x: x["total_gb"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--size-source", action="append", required=True,
                    help="TAG=SOURCE, e.g. bitnet=gguf_local  qwen=hf:qwen  (repeat per model)")
    ap.add_argument("--min-baseline", type=float, default=0.05)
    ap.add_argument("--results-dir", default="results")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    global R
    R = Path(a.results_dir)
    if a.out is None:
        a.out = str(R / "ranking.json")
    sizes = dict(s.split("=", 1) for s in a.size_source)

    # London Fog-style fail-closed gate: if a results ledger exists, it must verify before we rank.
    ledger_path = R / "ledger.jsonl"
    ledger_status = "no ledger found: results NOT integrity-checked"
    if ledger_path.exists():
        import ledger as _ledger          # ledger.py sits beside this file
        _ledger.require_clean(ledger_path)
        ledger_status = "ledger verified: " + _ledger.head(ledger_path)
    print(ledger_status)

    lic = load(R / "licences.json")
    packing = load(R / "packing.json") if (R / "packing.json").exists() else None

    runs = [load(p) for p in sorted(R.glob("baseline_*_rate*.json"))]
    if not runs:
        sys.exit("BLOCKED: no baseline_*.json found. Run baseline.py first.")

    # Gate: uncompressed baseline must clear the noise floor.
    by_tag = {}
    for r in runs:
        by_tag.setdefault(r["tag"], []).append(r)
    skipped = {}
    for tag, rs in list(by_tag.items()):
        base = [r for r in rs if r["rate"] >= 1.0]
        if not base:
            skipped[tag] = "no rate=1.0 baseline run"
            del by_tag[tag]
        elif base[0]["gsm8k_acc"] < a.min_baseline:
            skipped[tag] = f"baseline acc {base[0]['gsm8k_acc']:.3f} < {a.min_baseline}"
            del by_tag[tag]

    points = []
    for tag, rs in by_tag.items():
        if tag not in sizes:
            raise SystemExit(f"BLOCKED: no --size-source given for tag '{tag}'")
        m_gb, m_note = model_gb(tag, sizes[tag], lic, packing)
        for r in rs:
            if r["rate"] >= 1.0:
                l_gb, l_note = 0.0, "no compression"
            else:
                short = "bert" if "bert" in (r.get("lingua_model") or "") else "xlmr"
                l_gb, l_note = lingua_gb(lic, short), f"LLMLingua-2 {short}"
            total = m_gb + l_gb
            points.append({
                "tag": tag, "rate": r["rate"], "lingua": r.get("lingua_model"),
                "acc": r["gsm8k_acc"], "std_err": r["std_err"], "n": r["n"],
                "model_gb": m_gb, "model_size_note": m_note,
                "lingua_gb": l_gb, "lingua_note": l_note, "total_gb": total,
                "score": r["gsm8k_acc"] / (total + 1e-6),
                "token_reduction_ratio": r.get("token_reduction_ratio"),
                "source_file": f"baseline_{tag}_rate{r['rate']}",
            })

    points.sort(key=lambda p: p["score"], reverse=True)

    # Flag neighbours that are within noise of the best point.
    if points:
        b = points[0]
        for p in points:
            thr = 2 * math.sqrt(b["std_err"] ** 2 + p["std_err"] ** 2)
            p["accuracy_distinguishable_from_best"] = abs(p["acc"] - b["acc"]) > thr

    out = {
        "formula": "gsm8k_acc / (model_gb + lingua_gb + 1e-6)",
        "min_baseline": a.min_baseline,
        "size_sources": sizes,
        "skipped_models": skipped,
        "ranking": points,
        "pareto_frontier": pareto(points),
        "ledger_status": ledger_status,
        "caveats": [
            "n=200 gives std_err up to ~3.5 points; read accuracy_distinguishable_from_best.",
            "The ratio rewards small models; read the Pareto frontier too.",
            "BitNet and Qwen differ in model AND engine; this ranks accuracy per GB, not speed.",
        ],
    }
    Path(a.out).write_text(json.dumps(out, indent=2))
    print(f"ranked {len(points)} points; skipped: {skipped or 'none'}")
    for i, p in enumerate(points[:5], 1):
        print(f"{i}. {p['tag']} rate={p['rate']} acc={p['acc']:.3f} gb={p['total_gb']:.3f} score={p['score']:.3f}")
    print("wrote", a.out)


if __name__ == "__main__":
    main()
