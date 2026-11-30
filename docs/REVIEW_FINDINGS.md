# Review findings (second pass: full chat log and script logic read)

Source: the 3,690-line chat export and a read of baseline.py, objectives.py, packing.py, MASTER_PROMPT_v5.md.
None of these scripts has been run against a model. Findings are from reading, not execution.

## Fixed in this repo
1. **Noise threshold was wrong in the docs.** "Gaps under ~7 points are not distinguishable" is 2 x the error of ONE accuracy (7.1). For comparing two grid points it is ~10 points (2 x sqrt(2) x 3.54). `objectives.py` already used the 10-point formula; the docs now agree. Paired testing (McNemar on `per_sample`) is preferred since both runs use the same 200 questions.
2. **Realm-Quant statement in MASTER_PROMPT_v5.md line 15** said it is not a quantizer; it has an ONNX ternary quantizer (src/realm_quant/quantization.py). Fixed. (The other session's own log corrected this at line 3024 but the prompt was never updated.)

## Open, not changed
3. `baseline.py` token_reduction_ratio = original/used (2.0 means halved). This pipeline elsewhere describes a fraction removed. Pick one and state it in the report.
4. `baseline.py` force_tokens includes "$", newline and "?" in addition to operators; MASTER_PROMPT_v5 says force_tokens only for operators. Decide which is intended; it changes how much compression happens.
5. v5 D2/D8 mention `results/baseline.json`; baseline.py writes `results/baseline_<tag>_rate<r>.json`. The report template should read those files.
6. v5 D0.1 asks for bitnet.cpp and vLLM licences; `d0_check.py` records only Hugging Face model-card licence fields.
7. The card's GSM8K figures (58.38 vs 56.79) are Microsoft's 4-shot harness; this pipeline uses 8-shot plain prompts. Not comparable; use them only as sanity bounds.
8. `d0_check.py` records network errors as `exists: false` (see BLOCKERS.md 8).
9. Same `--seed` controls the test sample and the few-shot examples; changing it changes both.
10. Never found: the "scripts-only repo with a garbled README". The log lists candidates (Offline-first, Attorney, Coding-agent, cautious-octo-memory, four description-less Python repos) but none was read. `ljrseals-dev/Attorney` (capital A, with a Brute Genius config) could not be fetched here.
11. LLMLingua `force_reserve_digit` is confirmed present in llmlingua 0.2.2 source (D0 results), so the TypeError fallback in baseline.py should not trigger on that version.
