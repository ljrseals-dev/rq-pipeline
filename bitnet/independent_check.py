#!/usr/bin/env python3
"""independent_check.py : clean-room, differential check of the ranking logic.

Adapted from ljrseals-dev/schema scripts/independent_check.py. Same method, different subject:
  * CLEAN ROOM: copy only the scripts under test into a fresh temp folder and run them from an UNRELATED
    working directory, twice, and require identical output (determinism).
  * DIFFERENTIAL ORACLE: recompute the ranking with a SECOND, independently written implementation
    (written below from the plain formula, sharing no code with objectives.py) and compare.
  * MUTATION: break the inputs in ways the pipeline MUST notice (edit a result file, delete a baseline,
    collapse a baseline, remove a size). Any mutation that is accepted is a SURVIVOR and fails the run.

What a pass means: objectives.py computes the formula it documents, deterministically, and refuses the
listed bad inputs. What it does NOT mean: that any model result is true, that the formula is a good
scoring rule, or that real result files are genuine. All inputs here are SYNTHETIC.
Scope is the bundled formula and the mutations listed; it does not prove the scripts correct in general.

Usage:  python independent_check.py [report.json]      exit 0 = pass, 1 = fail
"""
import copy, hashlib, json, os, platform, shutil, subprocess, sys, tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
UNDER_TEST = ["objectives.py", "ledger.py"]
BERT = "microsoft/llmlingua-2-bert-base-multilingual-cased-meetingbank"
TOL = 1e-9


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


# ---- second implementation (the oracle): plain formula, written independently --------------------------
def oracle_ranking(runs, model_gb, lingua_gb, min_baseline=0.05):
    """runs: list of dicts. Returns {(tag, rate, lingua_key): score} for ranked points, plus skipped tags."""
    skipped, out = set(), {}
    tags = {r["tag"] for r in runs}
    for tag in tags:
        base = [r for r in runs if r["tag"] == tag and r["rate"] >= 1.0]
        if not base or base[0]["gsm8k_acc"] < min_baseline:
            skipped.add(tag)
    for r in runs:
        if r["tag"] in skipped:
            continue
        l = 0.0 if r["rate"] >= 1.0 else lingua_gb["bert" if "bert" in (r.get("lingua_model") or "") else "xlmr"]
        total = model_gb[r["tag"]] + l
        out[(r["tag"], r["rate"], "bert" if r["rate"] < 1.0 else "-")] = r["gsm8k_acc"] / (total + 1e-6)
    return out, skipped


# ---- synthetic inputs -----------------------------------------------------------------------------------
def make_inputs(R):
    runs = []
    def add(tag, rate, acc, lingua=None):
        n = 200; se = (acc * (1 - acc) / n) ** 0.5
        runs.append({"tag": tag, "rate": rate, "lingua_model": lingua, "gsm8k_acc": acc, "n": n,
                     "std_err": se, "token_reduction_ratio": 2.0 if rate < 1 else 1.0})
    add("bitnet", 1.0, 0.50); add("bitnet", 0.5, 0.45, BERT); add("bitnet", 0.7, 0.48, BERT)
    add("qwen", 1.0, 0.56);   add("qwen", 0.5, 0.51, BERT)
    lic = {"bitnet": {"repo": "x", "exists": True, "total_gb": 1.2},
           "qwen": {"repo": "y", "exists": True, "total_gb": 3.1},
           "llmlingua_0": {"exists": True, "total_gb": 2.2},
           "llmlingua_1": {"exists": True, "total_gb": 0.7}}
    R.mkdir(parents=True, exist_ok=True)
    for r in runs:
        name = f"baseline_{r['tag']}_rate{r['rate']}" + (("_bert" if r["lingua_model"] else "") if r["rate"] < 1 else "")
        (R / f"{name}.json").write_text(json.dumps(r))
    (R / "licences.json").write_text(json.dumps(lic))
    return runs


def run_objectives(site, results, cwd, extra=()):
    args = [sys.executable, str(site / "objectives.py"), "--results-dir", str(results),
            "--size-source", "bitnet=hf:bitnet", "--size-source", "qwen=hf:qwen", *extra]
    return subprocess.run(args, cwd=cwd, capture_output=True, text=True, timeout=60, check=False)


def main(report_path=None):
    report = {"python": sys.version.split()[0], "platform": platform.platform(),
              "oracle": "independent plain-formula reimplementation in this file",
              "sha256": {n: sha(HERE / n) for n in UNDER_TEST if (HERE / n).exists()},
              "synthetic_inputs_only": True}
    missing = [n for n in UNDER_TEST if not (HERE / n).exists()]
    if missing:
        report["passed"] = False; report["error"] = f"missing scripts under test: {missing}"
        print(json.dumps(report, indent=2)); return 1
    passed = True

    with tempfile.TemporaryDirectory(prefix="pipeline-independent-") as t:
        temp = Path(t)
        site = temp / "site"; site.mkdir()
        for n in UNDER_TEST:
            shutil.copy2(HERE / n, site / n)                      # clean room: ONLY these files
        cwd = temp / "unrelated-working-directory"; cwd.mkdir()
        R = temp / "results"
        runs = make_inputs(R)

        # 1. determinism: two runs, identical exit code, stdout, stderr, and ranking file
        first = run_objectives(site, R, cwd)
        rank1 = (R / "ranking.json").read_text() if (R / "ranking.json").exists() else None
        second = run_objectives(site, R, cwd)
        rank2 = (R / "ranking.json").read_text() if (R / "ranking.json").exists() else None
        report["clean_room"] = {"exit_code": first.returncode, "stderr": first.stderr.strip()[-400:]}
        report["deterministic"] = (first.returncode, first.stdout, first.stderr, rank1) == \
                                  (second.returncode, second.stdout, second.stderr, rank2)
        passed = passed and first.returncode == 0 and report["deterministic"] and rank1 is not None

        # 2. differential: recompute with the oracle and compare score by score
        diffs = []
        if rank1:
            got = json.loads(rank1)["ranking"]
            want, skipped = oracle_ranking(runs, {"bitnet": 1.2, "qwen": 3.1}, {"bert": 0.7, "xlmr": 2.2})
            got_map = {(p["tag"], p["rate"], "bert" if p["rate"] < 1.0 else "-"): p["score"] for p in got}
            for k in sorted(set(want) | set(got_map)):
                a, b = want.get(k), got_map.get(k)
                if a is None or b is None or abs(a - b) > TOL:
                    diffs.append({"point": list(k), "oracle": a, "objectives_py": b})
            report["differential"] = {"points_oracle": len(want), "points_objectives": len(got_map),
                                      "disagreements": diffs}
        passed = passed and not diffs and rank1 is not None

        # 3. mutations that MUST be refused or noticed. A mutation that is accepted is a SURVIVOR.
        survivors, tested = [], 0

        def fresh():
            d = temp / f"mut{tested}"; shutil.copytree(R, d)
            (d / "ranking.json").unlink(missing_ok=True)
            return d

        # 3a. edit a recorded result after it was put in the ledger  -> ledger must refuse the ranking
        d = fresh(); tested += 1
        for f in sorted(d.glob("baseline_*.json")):
            subprocess.run([sys.executable, str(site / "ledger.py"), "append", str(f), "--ledger", str(d / "ledger.jsonl")],
                           cwd=cwd, capture_output=True, text=True, timeout=60, check=False)
        v = d / "baseline_bitnet_rate1.0.json"
        v.write_text(v.read_text().replace('"gsm8k_acc": 0.5', '"gsm8k_acc": 0.99'))
        r = run_objectives(site, d, cwd)
        if r.returncode == 0:
            survivors.append("edit-recorded-result: ranking produced after a recorded file was edited")

        # 3b. delete the uncompressed baseline of a model that still has compressed runs
        d = fresh(); tested += 1
        (d / "baseline_bitnet_rate1.0.json").unlink()
        r = run_objectives(site, d, cwd)
        out = json.loads((d / "ranking.json").read_text()) if (d / "ranking.json").exists() else {"ranking": []}
        if any(p["tag"] == "bitnet" for p in out.get("ranking", [])):
            survivors.append("delete-baseline: bitnet still ranked with no rate=1.0 run")

        # 3c. collapse a baseline below the gate
        d = fresh(); tested += 1
        p = d / "baseline_qwen_rate1.0.json"; j = json.loads(p.read_text()); j["gsm8k_acc"] = 0.01; p.write_text(json.dumps(j))
        r = run_objectives(site, d, cwd)
        out = json.loads((d / "ranking.json").read_text()) if (d / "ranking.json").exists() else {"ranking": []}
        if any(p_["tag"] == "qwen" for p_ in out.get("ranking", [])):
            survivors.append("collapsed-baseline: qwen ranked with baseline accuracy 0.01")

        # 3d. remove a model size -> must fail, never default
        d = fresh(); tested += 1
        lic = json.loads((d / "licences.json").read_text()); del lic["qwen"]; (d / "licences.json").write_text(json.dumps(lic))
        r = run_objectives(site, d, cwd)
        if r.returncode == 0:
            survivors.append("missing-size: ranking produced without a size for qwen")

        # 3e. ask for a size source that does not exist -> must fail
        d = fresh(); tested += 1
        r = subprocess.run([sys.executable, str(site / "objectives.py"), "--results-dir", str(d),
                            "--size-source", "bitnet=hf:nonexistent", "--size-source", "qwen=hf:qwen"],
                           cwd=cwd, capture_output=True, text=True, timeout=60, check=False)
        if r.returncode == 0:
            survivors.append("bad-size-source: accepted hf:nonexistent")

        report["mutation"] = {"tested": tested, "survivors": survivors}
        passed = passed and not survivors and tested > 0

    report["passed"] = bool(passed)
    rendered = json.dumps(report, indent=2, sort_keys=True)
    if report_path:
        Path(report_path).write_text(rendered + "\n")
    print(rendered)
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1] if len(sys.argv) > 1 else None))
