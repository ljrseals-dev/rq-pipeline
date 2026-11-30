#!/usr/bin/env python3
"""results_audit.py : read-only audit of the pipeline's results, in the style of StackAlign's arbiter rules.

ADAPTED, not copied: StackAlign audits Linux host configuration. This audits RESULT FILES. It borrows the
method: evidence tiers, a mechanical severity rubric, "a gap is not a pass", a fixed verdict, and exit
codes. It does not judge whether a model is good. It judges whether the evidence supports the claims.

Evidence tiers (adapted from StackAlign sec.1; a finding needs Tier 1-3, Tier 4-6 give context only):
  T1  a results file written by a run of this pipeline (baseline_*.json, bench_*.json, ...) with its cmdline
  T2  a file derived from T1 by a stated formula (ranking.json, packing.json)
  T3  metadata read from a source at check time (licences.json, runtime_check.json)
  T4  a human statement or a model-card figure quoted in a doc
  T5  a design document or plan (MASTER_PROMPT, README)
  T6  an assumption (e.g. i2_s = 2-bit)  -> Open question only, never a finding

Severity (mechanical, adapted from StackAlign sec.2; highest evidenced row applies, never lowered to avoid escalation):
  CRITICAL  a ranking or claim exists that the evidence cannot support
            (ranked on a collapsed baseline; ledger failed; ranking from a model with no baseline run)
  HIGH      a comparison is presented that the evidence does not allow
            (two engines compared as like for like; a gap smaller than noise reported as a difference;
             compressed run with broken few-shot turns in chat mode)
  MEDIUM    a result is usable but its basis is brittle or unobserved
            (no ledger; force_reserve_digit silently not applied; token-reduction ratio missing)
  LOW       documentation or tidiness (a missing optional check)
  OPEN_Q    an untested assumption. Gets NO severity (StackAlign sec.4).

Verdict (StackAlign sec.11):  any open CRITICAL -> MISALIGNED (exit 2)
                              else any open HIGH/MEDIUM/LOW/INSUFFICIENT_EVIDENCE -> CONDITIONALLY ALIGNED (exit 1)
                              ALIGNED only with nothing open (exit 0). Baseline regression -> exit 3.
  INSUFFICIENT_EVIDENCE is a GAP, not a pass: a missing file is the absence of a measurement.

Usage:
  python results_audit.py --results-dir results --out results/audit_report.json
  python results_audit.py --assert-baseline results_prev/audit_report.json
"""
import argparse, json, math, sys
from pathlib import Path

SEV = ["CRITICAL", "HIGH", "MEDIUM", "LOW"]
RANK = {s: i for i, s in enumerate(SEV)}
findings, open_qs, gaps = [], [], []


def F(layer, key, sev, title, evidence, detail=""):
    """Stable identity is (layer, key), not a sequence number, so a baseline can be matched (StackAlign style)."""
    findings.append({"layer": layer, "key": key, "severity": sev, "title": title,
                     "evidence": evidence, "detail": detail})


def GAP(layer, key, what, needed):
    gaps.append({"layer": layer, "key": key, "status": "INSUFFICIENT_EVIDENCE", "what": what, "needed": needed})


def Q(qid, text, test):
    open_qs.append({"id": qid, "status": "OPEN_QUESTION", "text": text, "resolving_test": test})


def load(p):
    try:
        return json.loads(Path(p).read_text())
    except Exception as e:
        return {"__error__": f"{type(e).__name__}: {e}"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-dir", default="results")
    ap.add_argument("--out", default=None)
    ap.add_argument("--assert-baseline", default=None)
    ap.add_argument("--min-baseline", type=float, default=0.05)
    a = ap.parse_args()
    R = Path(a.results_dir)
    out = Path(a.out) if a.out else R / "audit_report.json"

    # ---- L1 integrity -------------------------------------------------------------------
    led = R / "ledger.jsonl"
    if not led.exists():
        F("L1-integrity", "no-ledger", "MEDIUM", "Results are not integrity-checked",
          "results/ledger.jsonl absent", "Run record_results.sh. Without it, an edited result cannot be detected.")
    else:
        try:
            sys.path.insert(0, str(Path(__file__).resolve().parent))
            import ledger as L
            ok, problems = L.verify(led)
            if not ok:
                F("L1-integrity", "ledger-broken", "CRITICAL", "Ledger verification failed",
                  "results/ledger.jsonl", "; ".join(problems[:5]))
        except Exception as e:
            GAP("L1-integrity", "ledger-unreadable", "ledger.py could not run", f"{type(e).__name__}: {e}")

    # ---- L2 baselines -------------------------------------------------------------------
    runs = [load(p) | {"__file__": p.name} for p in sorted(R.glob("baseline_*_rate*.json"))]
    runs = [r for r in runs if "__error__" not in r]
    if not runs:
        GAP("L2-baseline", "no-baseline-runs", "No baseline_*.json exists", "run baseline.py at rate 1.0 for each model")
    by_tag = {}
    for r in runs:
        by_tag.setdefault(r["tag"], []).append(r)
    for tag, rs in by_tag.items():
        base = [r for r in rs if r.get("rate", 1.0) >= 1.0]
        if not base:
            F("L2-baseline", f"{tag}:no-uncompressed-run", "CRITICAL",
              f"Model '{tag}' has compressed runs but no rate=1.0 baseline",
              ", ".join(r["__file__"] for r in rs), "A compression effect cannot be stated without an uncompressed reference.")
            continue
        if base[0]["gsm8k_acc"] < a.min_baseline:
            F("L2-baseline", f"{tag}:collapsed", "CRITICAL",
              f"Model '{tag}' baseline accuracy {base[0]['gsm8k_acc']:.3f} is below {a.min_baseline}",
              base[0]["__file__"], "Any ranking involving this model rests on noise. Check prompt format and answer parsing first.")
        for r in rs:
            if r.get("n", 0) < 200:
                F("L2-baseline", f"{tag}:{r['__file__']}:small-n", "MEDIUM", f"n={r.get('n')} is below the planned 200",
                  r["__file__"], "Standard error is wider than the plan assumed.")

    # ---- L3 comparisons -----------------------------------------------------------------
    for tag, rs in by_tag.items():
        base = [r for r in rs if r.get("rate", 1.0) >= 1.0]
        if not base:
            continue
        b = base[0]
        for r in rs:
            if r is b:
                continue
            thr = 2 * math.sqrt(b["std_err"] ** 2 + r["std_err"] ** 2)
            delta = r["gsm8k_acc"] - b["gsm8k_acc"]
            if abs(delta) <= thr:
                F("L3-comparison", f"{tag}:{r['__file__']}:within-noise", "HIGH",
                  f"Compression effect on '{tag}' is within noise (delta {delta:+.3f}, 2-sigma {thr:.3f})",
                  f"{b['__file__']} vs {r['__file__']}",
                  "Do not report this as an improvement or a loss. Increase n or report it as indistinguishable.")
            comp = r.get("compression", {})
            if r.get("rate", 1.0) < 1.0 and comp.get("force_reserve_digit") is False:
                F("L3-comparison", f"{tag}:{r['__file__']}:digits-not-reserved", "MEDIUM",
                  "force_reserve_digit was rejected by the installed llmlingua; digits may have been dropped",
                  r["__file__"], comp.get("force_reserve_digit_note", ""))
            if r.get("chat_template") and r.get("rate", 1.0) < 1.0 and (r.get("fewshot_turns_recovered") or 0) < r.get("n_shot", 8):
                F("L3-comparison", f"{tag}:{r['__file__']}:broken-turns", "HIGH",
                  f"Chat-mode few-shot turns recovered: {r.get('fewshot_turns_recovered')} of {r.get('n_shot', 8)}",
                  r["__file__"], "LLMLingua dropped Question/Answer markers; this is not a clean comparison.")

    # ---- L4 engines (the like-for-like rule) --------------------------------------------
    benches = [load(p) | {"__file__": p.name} for p in sorted(R.glob("bench_*_transformers_*.json"))]
    cpp = list(R.glob("bench_bitnet_bitnetcpp.txt"))
    if benches and cpp:
        Q("Q-ENGINE", "A transformers tokens/sec and a bitnet.cpp tokens/sec both exist. Are they being compared?",
          "Confirm the report never ranks or ratios figures across engines. They are different code paths.")
    elif not benches and not cpp:
        GAP("L4-speed", "no-speed-data", "No bench_* results", "run bench_tps.py and/or bench_bitnetcpp.sh")
    tags_with_bench = {b.get("model", "") for b in benches}
    if len(tags_with_bench) >= 2:
        engines = {b.get("engine") for b in benches}
        if len(engines) > 1:
            F("L4-speed", "mixed-engines", "HIGH", "Speed results use more than one engine",
              ", ".join(b["__file__"] for b in benches), "Report speed per engine only.")

    # ---- L5 weights / packing -----------------------------------------------------------
    hist = load(R / "ternary_histogram.json") if (R / "ternary_histogram.json").exists() else None
    if hist is None:
        GAP("L5-weights", "no-histogram", "ternary_histogram.json absent",
            "run ternary_histogram_real.py; until then zero fraction and entropy figures are hypothetical")
    elif "__error__" in hist:
        GAP("L5-weights", "histogram-unreadable", "ternary_histogram.json unreadable", hist["__error__"])
    else:
        if "per-tensor" in str(hist.get("granularity_assumption", "")):
            Q("Q-SCALE", "Histogram assumes one absmean scale per tensor. Does the BitNet technical report use that granularity?",
              "Read the report's quantization section; if per-group, rerun ternary_histogram_real.py with that grouping.")
    if not (R / "packing.json").exists():
        GAP("L5-weights", "no-packing", "packing.json absent", "run packing.py after the histogram")

    # ---- L6 provenance ------------------------------------------------------------------
    lic = load(R / "licences.json") if (R / "licences.json").exists() else None
    if lic is None:
        GAP("L6-provenance", "no-licences", "licences.json absent", "run d0_check.py")
    else:
        for k, v in (lic.items() if isinstance(lic, dict) else []):
            if isinstance(v, dict) and v.get("exists") and not v.get("license_field"):
                F("L6-provenance", f"{k}:no-licence-field", "LOW", f"{k} has no licence field in its model-card metadata",
                  "licences.json", "Read the repo's LICENSE file by hand.")
    rt = R / "runtime_check.json"
    if not rt.exists():
        GAP("L6-provenance", "no-runtime-check", "runtime_check.json absent", "run d0_check.py --engines transformers")
    ct = R / "chat_template_check.json"
    if not ct.exists():
        GAP("L6-provenance", "no-chat-template-check", "chat_template_check.json absent", "run d0_check.py")

    # ---- L7 ranking ---------------------------------------------------------------------
    rk = load(R / "ranking.json") if (R / "ranking.json").exists() else None
    if rk is None:
        GAP("L7-ranking", "no-ranking", "ranking.json absent", "run objectives.py")
    elif "__error__" not in rk:
        for tag, why in (rk.get("skipped_models") or {}).items():
            F("L7-ranking", f"{tag}:skipped", "LOW", f"Model '{tag}' excluded from the ranking: {why}", "ranking.json")
        pts = rk.get("ranking", [])
        if pts and not any(p.get("accuracy_distinguishable_from_best") for p in pts[1:]):
            F("L7-ranking", "no-distinguishable-winner", "HIGH",
              "No ranked point is distinguishable from the top one at 2 sigma",
              "ranking.json", "The ordering is noise. Do not name a winner.")
        if "no ledger" in str(rk.get("ledger_status", "")):
            F("L7-ranking", "ranked-unchecked", "MEDIUM", "Ranking was produced without a verified ledger", "ranking.json")

    # ---- standing assumptions (OPEN_Q, no severity) -------------------------------------
    Q("Q-QUANT-MAP", "Is bitnet.cpp quant type i2_s the 2-bit layout and tl1 the base-3 layout?",
      "Read bitnet.cpp's source or docs for each type; measure the resulting GGUF sizes against packing.json.")
    Q("Q-CHAT", "Do BitNet and Qwen answer better with the chat template than the plain prompt?",
      "Run baseline.py at rate 1.0 in both modes and compare accuracy beyond 2 sigma.")

    # ---- verdict ------------------------------------------------------------------------
    crit = [f for f in findings if f["severity"] == "CRITICAL"]
    anyopen = findings or gaps
    if crit:
        verdict, code = "MISALIGNED", 2
    elif anyopen or open_qs:
        verdict, code = "CONDITIONALLY ALIGNED", 1
    else:
        verdict, code = "ALIGNED", 0
    counts = {s: sum(1 for f in findings if f["severity"] == s) for s in SEV}
    report = {"verdict": verdict, "exit_code": code, "counts": counts,
              "insufficient_evidence": len(gaps), "open_questions": len(open_qs),
              "findings": sorted(findings, key=lambda f: (RANK[f["severity"]], f["layer"], f["key"])),
              "gaps": gaps, "open_question_list": open_qs,
              "boundaries": ["'Supported' means a results file backs the claim. It does not mean the model is good.",
                             "INSUFFICIENT_EVIDENCE is a gap, not a pass.",
                             "This audit reads files. It does not rerun any model or check hardware."]}

    # ---- baseline regression gate (StackAlign: stable (layer,key) identity) -------------
    if a.assert_baseline:
        bp = Path(a.assert_baseline)
        base = load(bp) if bp.exists() else {"__error__": "missing"}
        if "__error__" in base or "findings" not in base:
            report["regression"] = {"status": "BASELINE_INVALID", "path": str(bp)}
            code = 3
        else:
            old = {(f["layer"], f["key"]): f["severity"] for f in base["findings"]}
            new = {(f["layer"], f["key"]): f["severity"] for f in report["findings"]}
            added = [k for k in new if k not in old]
            worse = [k for k in new if k in old and RANK[new[k]] < RANK[old[k]]]
            report["regression"] = {"new": [list(k) for k in added], "severity_increased": [list(k) for k in worse]}
            if added or worse:
                code = 3
        report["exit_code"] = code

    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2))
    print(f"VERDICT: {report['verdict']}  (exit {report['exit_code']})")
    print("findings:", counts, "| insufficient evidence:", len(gaps), "| open questions:", len(open_qs))
    for f in report["findings"]:
        print(f"  [{f['severity']:8s}] {f['layer']:14s} {f['title']}")
    for g in gaps:
        print(f"  [GAP     ] {g['layer']:14s} {g['what']}")
    print("wrote", out)
    sys.exit(report["exit_code"])


if __name__ == "__main__":
    main()
