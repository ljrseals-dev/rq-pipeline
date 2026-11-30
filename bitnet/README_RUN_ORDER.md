# Run order: ternary (BitNet b1.58) vs full precision, with LLMLingua-2

Spec: `MASTER_PROMPT_v5.md`. Nothing below has been run by the author of these scripts.
Only Python syntax was checked. Treat every script as a draft until you run it.

## Files in this folder

| File | Step | State |
|---|---|---|
| `MASTER_PROMPT_v5.md` | spec | written |
| `setup.sh` | D1 environment | written, not run, bash not syntax-checked |
| `d0_check.py` | D0 licences, sizes, engine check | written, not run |
| `ternary_histogram_real.py` | D3 real weight histogram | written, not run |
| `baseline.py` | D2 GSM8K harness | written, not run |
| `bench_tps.py` | D7 speed, transformers engine | written, not run |
| `bench_bitnetcpp.sh` | D7 speed, bitnet.cpp engine | written, not run, bash not syntax-checked |
| `ab_quantizer.py` | optional synthetic quantizer A/B | written, numpy-only, run once in the authoring sandbox on synthetic data |
| `ledger.py` | tamper-evident hash chain of results (stdlib only) | written; chain logic tested on in-memory entries, file untested |
| `record_results.sh` | appends every results file to the ledger | written, not run |
| `results_audit.py` | StackAlign-style evidence audit of the results | written; verdict rules tested on fake inputs, file not run |
| `time_baseline.py` | times a few questions on your machine and projects total run time | written, untested (needs a model download) |
| `independent_check.py` | clean-room differential + mutation check of the ranking logic (method from the `schema` repo) | written; oracle arithmetic hand-checked, file not run |
| `packing.py` | D4 packing comparison | written, not run end to end (formulas hand-checked on fake numbers) |
| `objectives.py` | D6 score and ranking | written, not run end to end (formulas hand-checked on fake numbers) |

## Before you start
You still owe these answers (they change settings, not the order):
1. CPU model, RAM, GPU and VRAM. This decides `--device`, `--threads`, and run time.
2. OS (bitnet.cpp needs clang >= 18, cmake >= 3.22, Python >= 3.10 per its README).
3. Whether you want Brute Genius. The 14-point grid does not need it; a plain loop is enough.

## Steps, in order

### 1. Environment
```
bash setup.sh                      # add INSTALL_VLLM=1 only if you want to test vLLM
```
Then open `versions.txt`, copy the tested versions into the `PIN_ME` lines of `setup.sh`.

### 2. D0: facts, not assumptions
```
python d0_check.py --skip-generation       # licences and sizes only, no model loading
python d0_check.py --engines transformers  # tries a short generation per model
```
Read `results/licences.json`, `results/runtime_check.json` and `results/chat_template_check.json`.
The chat-template check runs in both modes (it loads tokenizers only, no weights). For each model it
records whether a chat template exists and whether it renders three turns (few-shot question,
few-shot answer, test question) in the right order, with the rendered text saved so you can read it.
If a model fails it, do not use `baseline.py --chat-template` for that model. Passing says only that
the template renders; it says nothing about answer quality.
Stop and note it in `BLOCKERS.md` if BitNet fails to load on transformers.
The licence field is the model-card metadata, not a substitute for reading each LICENSE file.

### 2b. Optional: quantizer A/B on synthetic tensors
```
python ab_quantizer.py
```
Compares Realm-Quant's ternary quantizer (per-output-channel scale, magnitude threshold) with the absmean
block-256 ternary on random matrices. NumPy only, standalone (both quantizers are copied in as a snapshot).
It tests reconstruction error on synthetic data, not LLM accuracy, so it cannot rank models and does not
feed `objectives.py`. It matters only if you decide to ternarize a full-precision model yourself; the
BitNet plan does not need it. Realm-Quant would ternarize every float tensor of rank >= 2 with 16 or more
elements, embeddings and output head included, which likely hurts accuracy (see the earlier blockers list).

### 3. D3: measure the real zero fraction
```
python ternary_histogram_real.py --out results/ternary_histogram.json
```
Check the printed counts. Confirm the per-tensor absmean scale matches the BitNet technical report
before trusting the zero fraction. This replaces every hypothetical figure (50 percent, 70 percent zeros).

### 3b. Time it before committing (CPU-only especially)
```
python time_baseline.py --model microsoft/bitnet-b1.58-2B-4T --tag bitnet --n-time 8 --threads 4
python time_baseline.py --model Qwen/Qwen2.5-1.5B-Instruct   --tag qwen   --n-time 8 --threads 4
```
Times 7 questions after one warm-up question, using `baseline.py`'s own prompt and generation settings,
and prints seconds per question plus a projected total for one run and for all 7 runs of that model.
The projection is a straight line (mean seconds per question times 200, plus compression time and one model
load per run), so treat it as a rough guide; the printed spread shows how much it varies. It writes
`results/timing_<tag>_rate<r>.json` and never writes a `baseline_*.json`, so it cannot affect the ranking or
the ledger. If a single run is too long, options in order of least damage: fewer few-shot examples, a smaller
`--max-new-tokens`, then fewer questions (which widens the standard error beyond the planned ~3.5 points).

### 4. D2: GSM8K accuracy
Uncompressed baselines first (these gate everything else):
```
python baseline.py --model microsoft/bitnet-b1.58-2B-4T --tag bitnet --rate 1.0
python baseline.py --model Qwen/Qwen2.5-1.5B-Instruct   --tag qwen   --rate 1.0
```
If either accuracy is under 5 percent the script warns. Do not rank anything on a collapsed baseline.
Check the answer-parsing and prompt-format notes in `baseline.py` first: a low score may come from
the plain `Question/Answer` prompt, not from the model.

Optional, and worth doing for the two instruct models: repeat the rate-1.0 baselines with the model's
chat template, then compare the two accuracies before choosing ONE mode for the whole grid:
```
python baseline.py --model microsoft/bitnet-b1.58-2B-4T --tag bitnet --rate 1.0 --chat-template
python baseline.py --model Qwen/Qwen2.5-1.5B-Instruct   --tag qwen   --rate 1.0 --chat-template
```
These write `baseline_<tag>-chat_rate1.0.json` (the tag gets a `-chat` suffix), so they never overwrite
the plain runs. `objectives.py` then treats `bitnet-chat` and `qwen-chat` as separate entries and demands
a `--size-source` for each, for example `--size-source bitnet-chat=gguf_local`. Do not rank plain and
chat-template runs together. In chat mode the output JSON records `fewshot_turns_recovered`: if LLMLingua
dropped a `Question:` or `Answer:` marker, fewer than 8 turns are recovered, and the compressed chat runs
are then not a clean comparison.

Then the compressed grid (rates 0.7, 0.5, 0.33; two LLMLingua models), per model:
```
for r in 0.7 0.5 0.33; do
  for l in microsoft/llmlingua-2-bert-base-multilingual-cased-meetingbank \
           microsoft/llmlingua-2-xlm-roberta-large-meetingbank; do
    python baseline.py --model <MODEL> --tag <TAG> --rate $r --lingua $l
  done
done
```
That is 7 runs per model, 14 total. Check `compression.force_reserve_digit` in each output JSON:
it records whether the installed llmlingua accepted that argument.

### 5. D7: speed, one engine at a time
```
python bench_tps.py --model microsoft/bitnet-b1.58-2B-4T --tag bitnet --device cpu
python bench_tps.py --model Qwen/Qwen2.5-1.5B-Instruct   --tag qwen   --device cpu
bash bench_bitnetcpp.sh                                   # BitNet only, bitnet.cpp engine
```
Report speed per engine. Do not compare transformers numbers to bitnet.cpp numbers as like for like.
The BitNet model card says the transformers path gives no speed or energy gain, so a flat result
there is expected.

### 6. D4: packing comparison
```
python packing.py
```
Reads `results/ternary_histogram.json` (required), `results/licences.json` and, if present,
`results/bitnet_gguf_size.txt`. Writes `results/packing.json` with computed bits per weight for
TQ2, TQ1 and the measured entropy bound, beside the measured on-disk sizes.
It stops with a clear message if the histogram is missing. It does not assume the `i2_s`/`tl1`
to TQ2/TQ1 mapping, and the entropy figure is a bound (no coder was run).

### 7. D6: score, ranking and Pareto view
You must name where each model's size comes from; the script never guesses:
```
python objectives.py \
  --size-source bitnet=gguf_local \
  --size-source qwen=hf:qwen
```
Other accepted sources: `hf:bitnet`, `hf:bitnet_gguf`, `packing:tq1` (or any key under `computed` in
`packing.json`). Use `--min-baseline 0.05` (default) to change the collapse gate,
and `--results-dir` if your results are not in `./results`.
Writes `results/ranking.json` with the sorted ranking, the Pareto frontier, any skipped models
and a flag for each point saying whether its accuracy differs from the best point by more than noise.

## Test status of these two scripts
The authoring sandbox blocked shell calls, `chdir`, `sys.argv` and module loading, so neither script
was run end to end. Only Python syntax was checked, and the Pareto filter, noise threshold and packing
arithmetic were re-typed by hand and checked on made-up numbers (that tests the formulas, not the files).
Likeliest places for a first-run bug: the `baseline_*_rate*.json` file-name match and the index order of
LLMLingua entries in `licences.json` (`llmlingua_0` = XLM-R, `llmlingua_1` = BERT-base, from `d0_check.py`).
If either fails, send me the traceback and I will fix it.

### 8. Tamper-evident results (borrowed from London Fog)
After each batch of runs:
```
bash record_results.sh        # appends every results file's hash to results/ledger.jsonl, then verifies
python ledger.py verify       # re-checks the chain and that no recorded file has changed
python ledger.py head         # prints the head hash
```
`objectives.py` now refuses to rank if `results/ledger.jsonl` exists and fails verification, and prints
whether the results were integrity-checked at all. **Copy the head hash somewhere outside this folder.**
The chain proves entries were not edited, deleted or reordered after the fact. It cannot detect someone
who rewrites every entry and the head consistently, and its timestamps are self-reported. It proves
nothing about who wrote a result. London Fog's timestamp authorities, transparency log and freeze are
deliberately NOT used: they exist to govern weight edits, and this plan edits no weights.

### 9. Claim-status tags in the report
Borrowed from London Fog's INVARIANTS file. Tag every claim in the final report as one of:
`MEASURED` (cites a `results/` file produced by a run), `COMPUTED` (derived from measured numbers by a
stated formula), `ASSUMED` (not tested; say what would test it), or `NOT MEASURED`. Do not write a claim
stronger than its tag. Example: the `i2_s` = 2-bit mapping is `ASSUMED` until checked.

### 10. Audit the evidence (StackAlign-style)
```
python results_audit.py                                   # writes results/audit_report.json
python results_audit.py --assert-baseline old/audit_report.json   # regression gate
```
Reads the `results/` files and reports findings with fixed severities, a fixed verdict and exit codes.
**This audits whether the evidence supports the claims. It does not judge whether a model is good.**

| Exit | Verdict | Meaning |
|---:|---|---|
| 0 | ALIGNED | nothing open (not reachable until the standing open questions are answered) |
| 1 | CONDITIONALLY ALIGNED | gaps, open questions or non-critical findings remain |
| 2 | MISALIGNED | at least one CRITICAL (ledger broken, collapsed baseline, compressed run with no uncompressed reference) |
| 3 | REGRESSION | a new finding or a worse severity against `--assert-baseline`, or the baseline file is missing or invalid |

Rules carried over from StackAlign's arbiter rules: a missing file is `INSUFFICIENT_EVIDENCE`, a gap and not
a pass; an untested assumption is an open question with no severity; severity is mechanical and is never
lowered to avoid escalation; findings are matched across runs by stable (layer, key) identity.
Two open questions are built in: `Q-QUANT-MAP` (is `i2_s` the 2-bit layout) and `Q-CHAT` (does the chat
template help). Answer them with the test each one names, then remove them from the script.

### 11. Independent check of the ranking logic (method from the `schema` repo)
```
python independent_check.py                 # prints a JSON report, exit 0 = pass, 1 = fail
python independent_check.py check_report.json
```
Copies only `objectives.py` and `ledger.py` into a fresh temp folder, runs them from an unrelated working
directory **twice** on synthetic inputs and requires identical output, recomputes every score with a
**second, independently written implementation** of the formula and compares score by score, then applies
mutations the pipeline must refuse: editing a recorded result, deleting a baseline, collapsing a baseline,
removing a model size, naming a size source that does not exist. An accepted mutation is a **survivor** and
fails the run. A pass means `objectives.py` computes its documented formula, deterministically, and refuses
those bad inputs. It does **not** mean any model result is true, that the formula is a good scoring rule,
or that real result files are genuine, and it uses synthetic inputs only. It proves nothing about general
correctness beyond the listed mutations. As the `schema` repo's own notes say, a workflow definition or an
earlier green run is not evidence that a later commit passed: re-run it after any change to either script.

## Known weak points (read before trusting any result)
- GSM8K n=200 has a standard error up to ~3.5 points. Differences between two grid points under ~10 points are not distinguishable (2 x the standard error of a difference between two independent 200-question accuracies; ~7 points is only 2 x the error of a single accuracy). Both runs use the same 200 questions, so a paired test (McNemar on the per_sample records) can be tighter and should be preferred.
- BitNet versus Qwen mixes model and engine effects (Qwen has no ternary or bitnet.cpp run).
- `baseline.py` defaults to a plain few-shot prompt. Instruct models may under-score; `--chat-template` tests that, but it is untested code.
- `force_reserve_digit` is not in the LLMLingua README; its acceptance depends on the installed version.
- The assumed `i2_s` = 2-bit and `tl1` = base-3 mapping is unverified.
- Embeddings, lm_head and norms are kept at higher precision, so whole-checkpoint bits per weight exceed the
  ternary-only figures.

## What each output file proves
Each `results/*.json` records its own command line, seed and timestamp. A claim in a report should cite one.
