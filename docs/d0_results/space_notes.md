# Space notes (D0)
Brute Genius is not connected, so 'node' vs caps is unresolved. Irrelevant: the grid is small and runs as a plain loop.

Arms (model side):
- A: microsoft/bitnet-b1.58-2B-4T (native ternary; already quantized, no quantize step)
- B: Qwen/Qwen2.5-1.5B-Instruct (full precision comparison)
- C (optional, UNVERIFIED): Qwen2.5-1.5B-Instruct exported to ONNX then ternarized with Realm-Quant (post-training). Needs an ONNX export and an ONNX Runtime eval path, neither tested. Note Realm-Quant would also ternarize embeddings/lm_head (rank-2 floats) unless excluded.

Prompt side: rate in {0.33, 0.5, 0.7} x 2 LLMLingua-2 models = 6 configs, plus an uncompressed reference (rate 1.0) per model arm.
Points: 2 arms x (6 + 1) = 14; with arm C = 21. Quantized checkpoints to make: 0 (A, B), 1-3 (C, per threshold_ratio).
Size accounting: measure on disk. Realm-Quant's .onnx stays full size (dequantized floats); use sidecar .npz + untouched tensors.
