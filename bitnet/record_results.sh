#!/usr/bin/env bash
# record_results.sh : append every result file to the hash-chained ledger, then verify.
# Run after each batch of runs, and COPY THE PRINTED HEAD HASH somewhere you control
# (an email to yourself, a note, another repo). The chain alone cannot detect a full rewrite.
set -euo pipefail
RES=${RES:-results}
for f in "$RES"/baseline_*.json "$RES"/bench_*.json "$RES"/ternary_histogram.json \
         "$RES"/packing.json "$RES"/licences.json "$RES"/runtime_check.json \
         "$RES"/chat_template_check.json "$RES"/ab_quantizer.json; do
  [ -f "$f" ] || continue
  # skip files already recorded with the same content
  if python ledger.py verify --no-files >/dev/null 2>&1 && grep -q "$(sha256sum "$f" | cut -d' ' -f1)" "$RES/ledger.jsonl" 2>/dev/null; then
    continue
  fi
  python ledger.py append "$f"
done
python ledger.py verify
echo "Copy the head hash above to somewhere outside this folder."
