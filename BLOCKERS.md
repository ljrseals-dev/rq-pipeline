# BLOCKERS (D0 status)

Nothing below was worked around.

1. **Hardware unknown.** The sandbox has no GPU, 2 CPUs and 7 GB RAM; that is not your machine. Need: your GPU/VRAM or CPU RAM, OS, CUDA driver. Minimum change: answer those.
2. **Load test not run** (`results/load_test.json`). BitNet needs a pinned transformers commit (or bitnet.cpp for its speed gains); Qwen needs transformers >= 4.37. Weights were not downloaded. Minimum change: your hardware answers and approval to download about 4-5 GB.
3. **Brute Genius not connected** (`results/brute_genius_tools.json`). Not required: use a plain loop. Say so if you still want it.
4. **Realm-Quant is ONNX-only.** No evidence it handles LLMs; arm C needs an ONNX export of Qwen and an ONNX Runtime GSM8K eval path (both untested). Minimum change: decide whether to try arm C.
5. **Realm-Quant would ternarize embeddings/lm_head** (any rank >= 2 float initializer). Likely hurts accuracy. Minimum change: add an exclusion list before arm C (this is a change to vendor code or a wrapper; not made).
6. **Hugging Face token / gated access:** not needed for the chosen models (MIT/Apache). The Llama-2 question is dropped.
7. **Max cost:** not answered. Plain loop on local hardware costs $0; confirm 0.

8. **`bitnet/d0_check.py` records network blocks as "exists: false".** In a sandbox whose proxy blocked Hugging Face it wrote `"exists": false` for every repo (cause: ProxyError 403). Run it on your own machine; treat any `exists:false` with a ProxyError text as "not checked". Suggested fix: write `exists: null` and `error_kind: "network"` for connection errors. Not applied.
9. **`bitnet/d0_check.py` chat-template check needs `transformers` installed** (it reported ModuleNotFoundError here). Run `setup.sh` first.
