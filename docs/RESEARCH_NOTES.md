# Research notes: ternary weights (for D0 and D7)

Scope: published work only. Nothing here describes Realm-Quant, which has not been read.
Figures are as reported by the cited papers, on their hardware and benchmarks, not measured here.

## 1. Post-training ternarization is hard
Source: PT2-LLM, https://arxiv.org/html/2510.03267v2
- The paper says ternarizing a pretrained LLM normally needs quantization-aware training, and that applying plain post-training ternarization degrades performance badly.
- PT2-LLM is training-free but uses a small calibration set (128 WikiText2 samples x 2048 tokens).
- Reported at 1.58 bits (WikiText2 perplexity / average of seven zero-shot tasks):

| Model | FP16 | PT2-LLM ternary |
|---|---|---|
| LLaMA-7B | 5.68 / 61.73% | 11.39 / 45.07% |
| LLaMA-13B | 5.09 / 63.81% | 9.11 / 48.64% |
| LLaMA-2-7B | 5.47 / 61.85% | 11.56 / 43.33% |

Implication: even a purpose-built post-training ternarizer loses roughly 15-18 accuracy points on easy zero-shot tasks for 7B models. GSM8K (multi-step reasoning) is typically more fragile than zero-shot multiple choice, so expect a large drop, possibly to near zero. This is an expectation to test, not a result.

## 2. Ternary-native models exist
Source: BitNet b1.58 2B4T technical report, https://arxiv.org/html/2504.12285v1
Ternary models like BitNet b1.58 are trained with ternary weights, which is a different situation from ternarizing a finished FP model. If Realm-Quant is post-training only and Llama-2-7b collapses, the fallback to ask the user about is a ternary-native model, not more grid points.

## 3. Packing and expected on-disk size
Source: Spectra 1.1, https://arxiv.org/html/2506.23025v1
- 2-bit packing (TQ2): each weight shifted to {0,1,2}, 2 bits each; blocks of 256 weights = 64 bytes + a 2-byte fp16 scale = 66 bytes -> 2.0625 bits/weight.
- Base-3 packing (TQ1): 5 trits per byte (3^5 = 243 <= 256) -> 1.6 bits/weight, near log2(3) = 1.585.
- The paper reports a GPU kernel for the 2-bit layout (speedups vs fp16 at high batch sizes on its hardware).

Use in D0.3: compare Realm-Quant's measured on-disk bits/weight to these reference points (`pipeline/ternary_histogram.reference_bits`) to identify its packing and its scale overhead. Embeddings, lm_head and norms are often left in higher precision, which raises whole-checkpoint bits/weight above these figures.

## 4. Measurement caution for this pipeline
- GSM8K n=200 has a standard error up to ~3.5 points. Differences between two grid points under ~10 points are not distinguishable (2 x the standard error of a difference between two independent 200-question accuracies; ~7 points is only 2 x the error of a single accuracy). Both runs use the same 200 questions, so a paired test (McNemar on the per_sample records) can be tighter and should be preferred.
- The ratio score divides accuracy by size; if accuracy collapses toward zero the ratio is dominated by noise. Require BF16 GSM8K to be well above noise before ranking anything.
