#!/usr/bin/env bash
# bench_bitnetcpp.sh : build bitnet.cpp, fetch the GGUF, run its own benchmark (D7).
# Steps follow the microsoft/BitNet README (Build from source + Benchmark sections).
# Run on YOUR machine. Needs: python>=3.10, cmake>=3.22, clang>=18 (README requirements).
# Results are written to results/bench_bitnet_bitnetcpp.txt. Raw output only; no numbers are invented.
set -euo pipefail

THREADS=${THREADS:-4}
N_TOKEN=${N_TOKEN:-128}      # README default
N_PROMPT=${N_PROMPT:-256}    # match bench_tps.py --prompt-len
QUANT=${QUANT:-i2_s}         # i2_s or tl1 (the two options setup_env.py lists)
mkdir -p results vendor

command -v cmake >/dev/null || { echo "BLOCKED: cmake not found"; exit 1; }
command -v clang >/dev/null || { echo "BLOCKED: clang not found (README asks for clang>=18)"; exit 1; }

[ -d vendor/BitNet ] || git clone --recursive https://github.com/microsoft/BitNet.git vendor/BitNet
cd vendor/BitNet

pip install -r requirements.txt
pip install -U "huggingface_hub[cli]"

# Model download + build, per the README.
huggingface-cli download microsoft/BitNet-b1.58-2B-4T-gguf --local-dir models/BitNet-b1.58-2B-4T
python setup_env.py -md models/BitNet-b1.58-2B-4T -q "$QUANT"

# The README names models/BitNet-b1.58-2B-4T/ggml-model-i2_s.gguf for i2_s.
MODEL="models/BitNet-b1.58-2B-4T/ggml-model-${QUANT}.gguf"
[ -f "$MODEL" ] || { echo "BLOCKED: expected $MODEL not found. List models/BitNet-b1.58-2B-4T and adjust."; exit 1; }

# Record on-disk size of what is actually run (feeds the D4/D6 size accounting).
ls -l "$MODEL" | tee ../../results/bitnet_gguf_size.txt

# The README's own benchmark script.
python utils/e2e_benchmark.py -m "$MODEL" -n "$N_TOKEN" -p "$N_PROMPT" -t "$THREADS" \
  | tee ../../results/bench_bitnet_bitnetcpp.txt

git rev-parse HEAD | tee ../../results/bitnetcpp_commit.txt
echo "done. Compare to transformers numbers per engine only; never cross-engine."
