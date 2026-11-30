# Release notes: BitNet ternary vs full-precision pipeline, v0.1.0-draft

Date: 2026-11-29. Status: **DRAFT. Nothing in this release has been run on real hardware.**

## What this is
A set of scripts and a spec for comparing a natively ternary model (microsoft/bitnet-b1.58-2B-4T) with a
full-precision model (Qwen/Qwen2.5-1.5B-Instruct) on GSM8K, with and without LLMLingua-2 compression of the
few-shot examples, plus a packing-size comparison and tamper-evident, audited results.
Start with `README_RUN_ORDER.md`. The spec is `MASTER_PROMPT_v5.md`.

## What was and was not checked
- CHECKED: every Python file parses. The formulas in the ranking, noise, Pareto, hash-chain and verdict logic
  were re-typed and checked on made-up numbers. The `ab_quantizer` comparison was run once on synthetic matrices.
- NOT CHECKED: no script has been executed end to end. `setup.sh`, `bench_bitnetcpp.sh` and `record_results.sh`
  were never syntax-checked by a shell. `ci_smoke.yml` and `ci_smoke.py` have never run.
- NO MODEL RESULT EXISTS. This release contains no accuracy, speed, or size measurement of any model. Any
  number in the docs that is attributed to a model card is that card's own figure on its own hardware.

## Open questions (carried in `results_audit.py`, not resolved)
- Q-QUANT-MAP: is bitnet.cpp quant type `i2_s` the 2-bit layout and `tl1` the base-3 layout?
- Q-CHAT: does the chat template help either model? (`baseline.py --chat-template` exists to test it.)
- Q-SCALE: does the BitNet report use per-tensor absmean scales, as `ternary_histogram_real.py` assumes?
- Whether `force_reserve_digit` is accepted by the installed `llmlingua` (baseline.py records the outcome).
- Whether BitNet loads under vLLM (unknown; `d0_check.py` records the result either way).

## Known limits
- GSM8K n=200 has a standard error up to ~3.5 points. Differences between two grid points under ~10 points are not distinguishable (2 x the standard error of a difference between two independent 200-question accuracies; ~7 points is only 2 x the error of a single accuracy). Both runs use the same 200 questions, so a paired test (McNemar on the per_sample records) can be tighter and should be preferred.
- BitNet vs Qwen mixes model and engine effects. Report speed per engine; never across engines.
- The ledger detects edits to recorded results. It cannot detect a consistent full rewrite, has no trusted
  timestamps and no signatures. Copy the head hash somewhere outside the folder.
- The audit and the independent check test the evidence and the logic, not whether a model is good.
- Dependency versions in `setup.sh` are unpinned (marked PIN_ME) until a first good install.

## Provenance
Methods borrowed, not code copied: the hash-chain idea from London Fog (reimagined-spoon), the severity,
verdict and regression-gate rules from StackAlign-Harness's arbiter rules, and the clean-room differential and
mutation pattern from the `schema` repo. `ab_quantizer.py` includes copies of functions from realm-quant
(`src/realm_quant/quantization.py`) and animated-waddle (`extras/ternary_codec.py`); both are noted in its header.

## Licence
**NONE CHOSEN.** The author's related repos carry mixed notices (an MIT file, an all-rights-reserved line, and a
README saying no licence has been chosen). Add a LICENSE before publishing; until then the default is all rights
reserved. Upstream licences (BitNet, Qwen2.5, LLMLingua-2, bitnet.cpp) must be recorded by `d0_check.py`, not assumed.

## Install location
Unzip into an empty repository root, flat. The scripts import each other by file name, and the CI workflow
runs `python ci_smoke.py` and `bash -n setup.sh` from the root.
