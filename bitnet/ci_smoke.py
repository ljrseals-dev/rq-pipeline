#!/usr/bin/env python3
"""ci_smoke.py : cheap CI checks. NO model downloads, NO network, NO GPU.

What it checks (and ONLY this):
  1. Every pipeline .py file compiles.
  2. packing.py and objectives.py run end to end on FAKE inputs written to a temp dir.
  3. objectives.py skips a model whose baseline accuracy is below the gate.
  4. objectives.py refuses to guess a size (missing --size-source is an error).
  5. The Pareto frontier keeps the expected points.

What it does NOT check: model loading, GSM8K accuracy, LLMLingua, bitnet.cpp, speed.
A green run says the glue code works. It says nothing about any model result.
The numbers below are FAKE and exist only to exercise code paths.
"""
import json, math, py_compile, subprocess, sys, tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
FILES = ["d0_check.py", "ternary_histogram_real.py", "baseline.py", "bench_tps.py",
         "packing.py", "objectives.py", "ab_quantizer.py", "ledger.py", "results_audit.py", "time_baseline.py", "independent_check.py"]
fails = []


def check(name, cond, detail=""):
    print(("PASS " if cond else "FAIL ") + name + (f"  [{detail}]" if detail and not cond else ""))
    if not cond:
        fails.append(name)


# 1. compile everything
for f in FILES:
    try:
        py_compile.compile(str(HERE / f), doraise=True)
        check(f"compiles: {f}", True)
    except py_compile.PyCompileError as e:
        check(f"compiles: {f}", False, str(e)[:200])

# 2. fake inputs
tmp = Path(tempfile.mkdtemp())
R = tmp / "results"
R.mkdir()
(R / "ternary_histogram.json").write_text(json.dumps({
    "ternary_weights": 2_000_000_000, "counts": {"neg": 7e8, "zero": 6e8, "pos": 7e8},
    "zero_fraction": 0.3, "granularity_assumption": "FAKE-CI",
    "non_ternary": {"bytes_as_stored": 1_000_000_000}, "cmdline": "CI"}))
(R / "licences.json").write_text(json.dumps({
    "bitnet": {"repo": "x", "exists": True, "total_gb": 1.2},
    "qwen": {"repo": "y", "exists": True, "total_gb": 3.1},
    "llmlingua_0": {"exists": True, "total_gb": 2.2},     # XLM-R
    "llmlingua_1": {"exists": True, "total_gb": 0.7}}))   # BERT-base
BERT = "microsoft/llmlingua-2-bert-base-multilingual-cased-meetingbank"


def baseline(tag, rate, acc, lingua=None):
    n = 200
    se = (acc * (1 - acc) / n) ** 0.5
    name = f"baseline_{tag}_rate{rate}" + (("_bert" if lingua else "") if rate < 1 else "")
    (R / f"{name}.json").write_text(json.dumps({
        "tag": tag, "rate": rate, "lingua_model": lingua, "gsm8k_acc": acc,
        "n": n, "std_err": se, "token_reduction_ratio": 2.0 if rate < 1 else 1.0}))


baseline("bitnet", 1.0, 0.50); baseline("bitnet", 0.5, 0.45, BERT)
baseline("qwen", 1.0, 0.56);   baseline("qwen", 0.5, 0.51, BERT)
baseline("dead", 1.0, 0.01)


def run(script, *args):
    return subprocess.run([sys.executable, str(HERE / script), *args],
                          capture_output=True, text=True)


p = run("packing.py", "--results-dir", str(R))
check("packing.py exits 0 on fake histogram", p.returncode == 0, p.stderr[-300:] + p.stdout[-200:])
if (R / "packing.json").exists():
    pk = json.loads((R / "packing.json").read_text())
    check("packing: TQ2 = 2.0625 bits", abs(pk["computed"]["tq2_with_scale"]["bits_per_weight"] - 2.0625) < 1e-9)
    check("packing: entropy bound < log2(3)", pk["entropy_bits_per_weight"] < math.log2(3))
else:
    check("packing.json written", False)

args = ["--results-dir", str(R), "--size-source", "bitnet=hf:bitnet",
        "--size-source", "qwen=hf:qwen", "--size-source", "dead=hf:qwen"]
o = run("objectives.py", *args)
check("objectives.py exits 0 on fake results", o.returncode == 0, o.stderr[-300:] + o.stdout[-200:])
if (R / "ranking.json").exists():
    rk = json.loads((R / "ranking.json").read_text())
    check("collapsed model 'dead' is skipped", "dead" in rk["skipped_models"])
    check("4 points ranked (2 models x 2 settings)", len(rk["ranking"]) == 4, str(len(rk["ranking"])))
    check("best score is the small BitNet baseline",
          rk["ranking"][0]["tag"] == "bitnet" and rk["ranking"][0]["rate"] == 1.0)
    front = {(p["tag"], p["rate"]) for p in rk["pareto_frontier"]}
    check("Pareto keeps bitnet@1.0 and qwen@1.0", {("bitnet", 1.0), ("qwen", 1.0)} <= front, str(front))
else:
    check("ranking.json written", False)

# 3b. quantizer A/B runs standalone and produces the expected rows
ab_out = tmp / "ab.json"
a = run("ab_quantizer.py", "--out", str(ab_out))
check("ab_quantizer.py exits 0 (numpy only)", a.returncode == 0, a.stderr[-300:])
if ab_out.exists():
    rows = json.loads(ab_out.read_text())["rows"]
    check("ab: 10 rows (2 datasets x (3 thresholds + 2 packings))", len(rows) == 10, str(len(rows)))
    base3 = [r for r in rows if "base3" in r["method"]]
    two = [r for r in rows if "absmean" in r["method"] and "2bit" in r["method"]]
    check("ab: base3 uses fewer bits than 2bit", all(b["bits_per_weight"] < t["bits_per_weight"] for b, t in zip(base3, two)))
    check("ab: packing does not change error (lossless)", all(abs(b["rel_err"] - t["rel_err"]) < 1e-9 for b, t in zip(base3, two)))
else:
    check("ab_quantizer.json written", False)

# 3c. ledger: records, verifies, and fails closed on tampering
led = R / "ledger.jsonl"
for f in sorted(R.glob("baseline_*.json")):
    r_ = run("ledger.py", "append", str(f), "--ledger", str(led))
    if r_.returncode != 0:
        check("ledger append " + f.name, False, r_.stderr[-200:]); break
v = run("ledger.py", "verify", "--ledger", str(led))
check("ledger verifies on clean results", v.returncode == 0, v.stdout[-300:])
o3 = run("objectives.py", *args)
check("objectives.py ranks when ledger is clean", o3.returncode == 0, o3.stdout[-300:] + o3.stderr[-200:])
# tamper with one recorded result, then the ledger and the ranking must both fail
victim = sorted(R.glob("baseline_bitnet_rate1.0.json"))[0]
victim.write_text(victim.read_text().replace('"gsm8k_acc": 0.5', '"gsm8k_acc": 0.99'))
v2 = run("ledger.py", "verify", "--ledger", str(led))
check("ledger FAILS after a result file is edited", v2.returncode != 0)
o4 = run("objectives.py", *args)
check("objectives.py REFUSES to rank on a broken ledger", o4.returncode != 0 and "LEDGER FAILED" in (o4.stdout + o4.stderr),
      (o4.stdout + o4.stderr)[-300:])

# 3d. results_audit.py: verdicts follow the rules on a controlled results dir
au = run("results_audit.py", "--results-dir", str(R), "--out", str(tmp / "audit.json"))
if (tmp / "audit.json").exists():
    rep = json.loads((tmp / "audit.json").read_text())
    check("audit: broken ledger from step 3c yields MISALIGNED (exit 2)", au.returncode == 2 and rep["verdict"] == "MISALIGNED",
          f"exit {au.returncode} verdict {rep.get('verdict')}")
    check("audit: reports the ledger finding", any(f["key"] == "ledger-broken" for f in rep["findings"]))
    check("audit: missing files are INSUFFICIENT_EVIDENCE, not passes", rep["insufficient_evidence"] > 0)
    check("audit: standing open questions are listed", rep["open_questions"] >= 2)
    base = tmp / "base_audit.json"
    base.write_text(json.dumps({"findings": []}))
    ag = run("results_audit.py", "--results-dir", str(R), "--out", str(tmp / "audit2.json"), "--assert-baseline", str(base))
    check("audit: new findings against an empty baseline give exit 3", ag.returncode == 3, f"exit {ag.returncode}")
    ab = run("results_audit.py", "--results-dir", str(R), "--out", str(tmp / "audit3.json"), "--assert-baseline", str(tmp / "nope.json"))
    check("audit: a missing baseline fails closed (exit 3)", ab.returncode == 3, f"exit {ab.returncode}")
else:
    check("audit_report written", False, au.stderr[-300:])

# 3e. independent clean-room check passes on a clean checkout (differential + mutation)
ic = subprocess.run([sys.executable, str(HERE / "independent_check.py"), str(tmp / "ic.json")],
                    capture_output=True, text=True, timeout=300)
check("independent_check.py passes", ic.returncode == 0, ic.stdout[-500:] + ic.stderr[-300:])
if (tmp / "ic.json").exists():
    icr = json.loads((tmp / "ic.json").read_text())
    check("independent check: deterministic", icr.get("deterministic") is True)
    check("independent check: no differential disagreements", not icr.get("differential", {}).get("disagreements", [1]))
    check("independent check: no mutation survivors", not icr.get("mutation", {}).get("survivors", [1]))

# 4. refuses to guess a size
o2 = run("objectives.py", "--results-dir", str(R), "--size-source", "bitnet=hf:bitnet")
check("missing --size-source for a model is an error", o2.returncode != 0)

print()
print("FAILED:", fails if fails else "none")
sys.exit(1 if fails else 0)
