#!/usr/bin/env bash
# setup.sh : environment bootstrap for the v5 pipeline (D1).
# Run on YOUR machine. Stops on the first error (no silent workarounds).
# Pins marked PIN_ME must be filled after the first successful install:
#   run `pip freeze > versions.txt` and copy the versions you tested into this file.
set -euo pipefail

PY=${PY:-python3.11}
VENV=${VENV:-.venv}
TRANSFORMERS_COMMIT="096f25ae1f501a084d8ff2dcaf25fbc2bd60eba4"   # from the BitNet model card
BUILD_BITNET_CPP=${BUILD_BITNET_CPP:-0}                           # set 1 to clone bitnet.cpp

command -v "$PY" >/dev/null || { echo "BLOCKED: $PY not found"; exit 1; }
mkdir -p results vendor

"$PY" -m venv "$VENV"
# shellcheck disable=SC1091
source "$VENV/bin/activate"
python -m pip install --upgrade pip

# Core deps. PIN_ME: replace unpinned names with ==versions after the first good run.
pip install torch numpy safetensors huggingface_hub datasets llmlingua

# Transformers at the exact commit the BitNet model card requires.
pip install "git+https://github.com/huggingface/transformers.git@${TRANSFORMERS_COMMIT}"

# Optional: vLLM (D0 tests whether it can run these models; install only if you want that test).
if [ "${INSTALL_VLLM:-0}" = "1" ]; then
  pip install vllm   # PIN_ME: vLLM dictates the torch version; resolve together
fi

# Optional: bitnet.cpp (required for BitNet's efficiency gains per the model card).
if [ "$BUILD_BITNET_CPP" = "1" ]; then
  [ -d vendor/BitNet ] || git clone --recursive https://github.com/microsoft/BitNet vendor/BitNet
  echo "bitnet.cpp cloned. Follow its README to build and convert the GGUF."
fi

# Import checks (D1 requirement).
python -c "from llmlingua import PromptCompressor; print('llmlingua ok')"
python -c "import transformers, torch; print('transformers', transformers.__version__, 'torch', torch.__version__)"

# Record versions and repo commits.
pip freeze > versions.txt
for d in vendor/*/; do
  if [ -d "${d}.git" ]; then echo "$(basename "$d") $(git -C "$d" rev-parse HEAD)" >> versions.txt; fi
done
echo "setup complete; see versions.txt"
