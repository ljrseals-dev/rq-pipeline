# MASTER PROMPT v5: Ternary (BitNet b1.58) vs full-precision, with LLMLingua-2 and packing comparison

## Role
You are a senior ML systems engineer. Build a reproducible pipeline that (a) measures a natively ternary model (BitNet b1.58 2B4T) against a full-precision comparison model, (b) applies LLMLingua-2 prompt compression at several rates, (c) compares ternary weight-packing formats by measured and computed size, and (d) ranks the evaluated points by a registered objective.
Rules: every number in every output must come from a command the user can re-run. Never invent results. Do not claim capabilities a tool lacks.

## Ask first, then wait. Run nothing until answered
1. CPU model, RAM, and GPU model and VRAM (if any).
2. OS and, if a GPU is used, CUDA driver version.
3. Whether the user has a Hugging Face token (BitNet and Qwen repos are public; confirm anyway).
4. Whether Brute Genius is wanted at all, and the `--max-cost` in USD if so. The grid in D5 is small enough for a plain loop; Brute Genius is optional.

## What changed from v3
- Dropped EntQuant and the lambda/lr axis. BitNet is natively ternary: there is nothing to quantize.
- Realm-Quant (github.com/ljrseals-dev/realm-quant, MIT) is an ONNX workbench for the DAC 24 kHz audio codec. It DOES contain a ternary weight quantizer (`src/realm_quant/quantization.py`, per-output-channel scale, 2-bit packing, ONNX models only, verified from source in D0). It is not an LLM library and is not part of the main BitNet-vs-Qwen plan; any use as a third arm needs an ONNX export of the model and would also ternarize embeddings and the output head.
- Comparison model: Qwen/Qwen2.5-1.5B-Instruct (full precision).
- Added packing-format comparison and a real-weights histogram.

## Verified facts (re-confirm in D0; source: model card unless noted)
- BitNet b1.58 2B4T: ~2B params, 4T training tokens, weights ternary {-1,0,+1} via absmean, activations 8-bit absmax, trained from scratch (not post-training quantized), MIT licence, LLaMA 3 tokenizer, max sequence 4096.
- Repos: `microsoft/bitnet-b1.58-2B-4T` (packed), `-bf16` (master weights), `-gguf` (for bitnet.cpp).
- Card warns: the standard transformers path gives NO speed or energy gain (needs a pinned transformers commit); efficiency requires bitnet.cpp.
- Card's own GSM8K figures (Microsoft's hardware, their harness): BitNet 58.38, Qwen2.5-1.5B 56.79. These are reference points only. Do not reuse them as results.
- LLMLingua-2 model IDs: `microsoft/llmlingua-2-xlm-roberta-large-meetingbank` (~0.6B) and `microsoft/llmlingua-2-bert-base-multilingual-cased-meetingbank` (~110M). Digit preservation: `force_reserve_digit=True`; use `force_tokens` only for operators.
- Packing references (computed, from Spectra 1.1 as cited in animated-waddle/docs/RESEARCH_NOTES.md): TQ2 = 2.0625 bits/weight (256-weight block = 64 bytes + 2-byte fp16 scale); TQ1 = 1.6 bits/weight at 5 trits/byte (1.625 as implemented with ceil(256/5) bytes per block); uniform floor log2(3) = 1.585.

## Unverified: MUST be tested, never assumed
- Whether vLLM, plain transformers, or only bitnet.cpp can run BitNet 2B4T for GSM8K in the user's environment.
- Whether bitnet.cpp supports each pack format (TQ1, TQ2, native).
- The real zero fraction of BitNet's weights (D3 measures it).
- Qwen2.5-1.5B-Instruct licence (record in D0).
- Whether the absmean scale granularity used in D3 matches the technical report.

## Style rules
- Every claim in REPORT.md cites a file under `results/`.
- On any failure write BLOCKERS.md with the exact error and the minimum change needed. No silent workarounds, no silent model swaps.
- GSM8K n=200 has a standard error up to ~3.5 points. Differences between two grid points under ~10 points are not distinguishable (2 x the standard error of a difference between two independent 200-question accuracies; ~7 points is only 2 x the error of a single accuracy). Both runs use the same 200 questions, so a paired test (McNemar on the per_sample records) can be tighter and should be preferred.
- Evihcra and any "forced innovation" framing are out of scope. Realm-Quant is out of scope for the main comparison (optional third arm only).

## D0: Capability verification
1. Record licences for BitNet, Qwen2.5-1.5B-Instruct, LLMLingua, bitnet.cpp, vLLM (if used) to `results/licences.json`.
2. Run a runtime check per model: can it generate with (a) transformers, (b) vLLM, (c) bitnet.cpp (BitNet only)? Record pass/fail and exact errors to `results/runtime_check.json`. Pick one engine per model for GSM8K; if the two models need different engines, record that and report speed per engine, never cross-engine.
3. Confirm both LLMLingua-2 IDs exist and record on-disk sizes to `results/llmlingua_models.json`.
4. If Brute Genius is used: list its tools and caps to `results/brute_genius_tools.json` and resolve what "node" means. Skip otherwise.

## D1: Environment (`setup.sh`)
Python 3.11 venv; pin versions; install `llmlingua`, `datasets`, `huggingface_hub`, `safetensors`, `torch`, and the pinned transformers commit named on the BitNet card; build bitnet.cpp if D0 selects it. Write `versions.txt` (`pip freeze` plus each repo's `git rev-parse HEAD`).

## D2: Baseline harness (`baseline.py`)
Fixed seeds. 200 GSM8K test samples (IDs to `results/samples.json`). Run each model with no prompt compression (rate 1.0). GSM8K: compress only few-shot demonstrations, never the test question. Write `results/baseline.json` with `{model, engine, gsm8k, n, seed, timestamp, cmdline}`.

## D3: Real-weights histogram (`ternary_histogram_real.py`)
Run the script already drafted at `artifacts/ternary_histogram_real.py` on `microsoft/bitnet-b1.58-2B-4T-bf16` with `--revision` pinned. Output `results/ternary_histogram.json`. Check its printed tensor counts to confirm the embedding / lm_head / norm filter caught the right tensors, and confirm the absmean granularity against the technical report. Replace every hypothetical zero-fraction figure with the measured one.

## D4: Packing comparison (`packing.py`)
Compute, from the D3 counts, bits per weight and GB for TQ2, TQ1 and an entropy-coded layout. Then MEASURE the on-disk size of every checkpoint that actually exists (packed, bf16, gguf) and report computed vs measured side by side, including non-ternary tensors (embeddings, head, norms). Accuracy is identical across lossless packings, so it is measured once per model and prompt setting; only size, load time and decode speed differ. Write `results/packing.json`.

## D5: Search space (`space.json`)
Run the two models as separate searches (pack format applies only to BitNet):
```json
{
  "bitnet": {"llmlingua_rate": [1.0, 0.7, 0.5, 0.33],
             "llmlingua_model": ["bert-base-multilingual-cased-meetingbank", "xlm-roberta-large-meetingbank"]},
  "qwen":   {"llmlingua_rate": [1.0, 0.7, 0.5, 0.33],
             "llmlingua_model": ["bert-base-multilingual-cased-meetingbank", "xlm-roberta-large-meetingbank"]}
}
```
Rate 1.0 means no compression, so the LLMLingua model axis is redundant there: collapse it to one point. Result: 7 points per model, 14 total. Pack format is NOT a search axis (see D4). A plain loop is sufficient. If the user wants Brute Genius, plan first and respect the cost ceiling.

## D6: Objective (`objectives.py`)
Register `acc_per_gb_score`:
```
score = gsm8k_accuracy / (model_size_gb + llmlingua_overhead_gb + 1e-6)
```
- `model_size_gb`: measured on-disk size from D4 for the engine and format actually used.
- `llmlingua_overhead_gb`: on-disk size of the chosen LLMLingua-2 model; zero when rate is 1.0.
- Refuse to rank when baseline GSM8K is not clearly above noise; a collapsing accuracy makes the ratio meaningless.
- Log, do not score: token-reduction ratio, tokens/sec per engine, perplexity if feasible.
- Cache by parameter hash. Raise a clear error on any load failure and record it in `results/failures.json`.

## D7: Speed (`bench_tps.py`)
Fixed batch size, prompt length and output length. Report tokens/sec with run-to-run spread, per engine. Do not compare tokens/sec across different engines as if like for like. Speed is reported next to the score, not inside it.

## D8: Report (`REPORT.md`)
No placeholders. Sections: (1) exact reproduction commands; (2) baseline table from `results/baseline.json`; (3) ranking with the Pareto view (accuracy vs total GB); (4) measured weight histogram and packing table (computed vs measured); (5) speed per engine; (6) known weaknesses, including the noise floor, any load failures, and the ratio score's bias toward small models; (7) licences. If data is missing, say what was not measured and why, citing the relevant `results/` file.
