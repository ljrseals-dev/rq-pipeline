#!/usr/bin/env python3
"""ledger.py : tamper-evident, hash-chained log of pipeline results (stdlib only).

Borrowed from London Fog (reimagined-spoon) ONLY the local hash-chain idea: each entry commits to the
previous one, so editing, deleting or reordering an earlier entry is DETECTABLE.

What this proves:    integrity and ordering of the recorded entries, given the final head hash.
What this does NOT:  prove WHEN anything happened (no trusted timestamp; the `ts` field is the local
                     clock and is self-reported), prove WHO wrote it (no signature), or stop someone who
                     can rewrite the whole file AND the stored head. To detect that, copy the printed head
                     hash somewhere you control (email it to yourself, commit it elsewhere).
No timestamp authority, transparency log, witnesses or freeze: those solve a different problem.

Usage:
  python ledger.py append results/baseline_bitnet_rate1.0.json     # add a file's hash to the chain
  python ledger.py verify                                          # chain + that files still match
  python ledger.py head                                            # print the head hash to copy out
"""
import argparse, hashlib, json, sys, time
from pathlib import Path

LEDGER = Path("results/ledger.jsonl")
GENESIS = "0" * 64


def canon(obj):
    """Deterministic JSON: sorted keys, no spaces, UTF-8 (a small stand-in for RFC 8785 JCS)."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def entry_hash(body):
    return hashlib.sha256(canon(body)).hexdigest()


def read_entries(path=LEDGER):
    if not Path(path).exists():
        return []
    out = []
    for i, line in enumerate(Path(path).read_text().splitlines(), 1):
        if not line.strip():
            continue
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError as e:
            raise SystemExit(f"LEDGER CORRUPT: line {i} is not valid JSON ({e})")
    return out


def append(file_path, ledger=LEDGER, note=""):
    p = Path(file_path)
    if not p.exists():
        raise SystemExit(f"BLOCKED: {p} does not exist")
    ledger = Path(ledger)
    ledger.parent.mkdir(parents=True, exist_ok=True)
    entries = read_entries(ledger)
    prev = entries[-1]["hash"] if entries else GENESIS
    body = {"index": len(entries), "prev": prev, "file": str(p),
            "file_sha256": sha256_file(p), "ts_self_reported": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "note": note}
    body["hash"] = entry_hash({k: v for k, v in body.items() if k != "hash"})
    with open(ledger, "a") as f:
        f.write(json.dumps(body, sort_keys=True) + "\n")
    return body


def verify(ledger=LEDGER, check_files=True):
    """Returns (ok, problems). Fails closed: any problem means ok is False."""
    problems = []
    entries = read_entries(ledger)
    prev = GENESIS
    for i, e in enumerate(entries):
        if e.get("index") != i:
            problems.append(f"entry {i}: index is {e.get('index')} (reordered or deleted entry)")
        if e.get("prev") != prev:
            problems.append(f"entry {i}: prev hash does not match the entry before it")
        body = {k: v for k, v in e.items() if k != "hash"}
        if entry_hash(body) != e.get("hash"):
            problems.append(f"entry {i}: its own hash does not match its contents (entry edited)")
        prev = e.get("hash", "")
        if check_files:
            fp = Path(e["file"])
            if not fp.exists():
                problems.append(f"entry {i}: file {fp} is missing")
            elif sha256_file(fp) != e["file_sha256"]:
                problems.append(f"entry {i}: file {fp} changed since it was recorded")
    return (not problems), problems


def head(ledger=LEDGER):
    e = read_entries(ledger)
    return e[-1]["hash"] if e else GENESIS


def require_clean(ledger=LEDGER):
    """Call at the top of objectives.py. Fail closed: a broken chain stops the ranking."""
    if not Path(ledger).exists():
        return  # no ledger yet: nothing to verify (objectives.py prints that it is unchecked)
    ok, problems = verify(ledger)
    if not ok:
        raise SystemExit("LEDGER FAILED, refusing to rank:\n  " + "\n  ".join(problems))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("append"); a.add_argument("file"); a.add_argument("--note", default="")
    a.add_argument("--ledger", default=str(LEDGER))
    v = sub.add_parser("verify"); v.add_argument("--ledger", default=str(LEDGER))
    v.add_argument("--no-files", action="store_true")
    h = sub.add_parser("head"); h.add_argument("--ledger", default=str(LEDGER))
    args = ap.parse_args()
    if args.cmd == "append":
        e = append(args.file, args.ledger, args.note)
        print(f"appended #{e['index']} {e['file']}  head={e['hash']}")
    elif args.cmd == "verify":
        ok, problems = verify(args.ledger, check_files=not args.no_files)
        print("LEDGER OK" if ok else "LEDGER FAILED")
        for p in problems:
            print("  -", p)
        print("head:", head(args.ledger))
        sys.exit(0 if ok else 1)
    elif args.cmd == "head":
        print(head(args.ledger))


if __name__ == "__main__":
    main()
