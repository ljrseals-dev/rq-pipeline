#!/usr/bin/env python3
"""time_baseline.py : measure how long baseline.py takes per question on THIS machine, then extrapolate.

Why: on a CPU-only machine, 200 GSM8K questions with an 8-shot prompt can take a long time. Measure 5-10
questions first, then decide whether to commit to all 14 runs, lower --n, or cut few-shot examples.

It runs baseline.py's own code path (same prompt, same generation settings) for a few questions and
reports seconds per question. It does NOT write a baseline_*.json (so it cannot pollute the ledger or the
ranking); it writes results/timing_<tag>.json instead.

HONEST LIMITS
  * The projection is a straight-line extrapolation: total = per_question * n. Questions differ in length
    and answers differ in length, so real runs vary. A spread over the sampled questions is reported.
  * The first question includes warm-up cost; it is reported separately and excluded from the mean.
  * LLMLingua compression time (a one-off per run) is measured separately when --rate < 1.0.
  * Tokens/sec here is generation throughput under baseline.py's settings, NOT the controlled benchmark
    (use bench_tps.py for that).

Usage:
  python time_baseline.py --model microsoft/bitnet-b1.58-2B-4T --tag bitnet --n-time 8 --threads 4
  python time_baseline.py --model Qwen/Qwen2.5-1.5B-Instruct   --tag qwen   --n-time 8 --rate 0.5
"""
import argparse, json, statistics, sys, time, importlib.util
from pathlib import Path


def load_baseline_module():
    here = Path(__file__).resolve().parent
    spec = importlib.util.spec_from_file_location("baseline_mod", here / "baseline.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--rate", type=float, default=1.0)
    ap.add_argument("--lingua", default=None)
    ap.add_argument("--n-time", type=int, default=8, help="questions to time (the first is warm-up)")
    ap.add_argument("--n-full", type=int, default=200, help="size of the real run to project to")
    ap.add_argument("--runs-planned", type=int, default=7, help="runs per model in the grid (7 per model in v5)")
    ap.add_argument("--max-new-tokens", type=int, default=256)
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--chat-template", action="store_true")
    ap.add_argument("--out-dir", default="results")
    a = ap.parse_args()
    if a.n_time < 3:
        sys.exit("BLOCKED: --n-time must be at least 3 (one warm-up plus two timed questions).")

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    if a.threads:
        torch.set_num_threads(a.threads)
    torch.manual_seed(a.seed)
    bl = load_baseline_module()
    lingua = a.lingua or bl.LINGUA_IDS["bert"]

    # same sampling and few-shot construction as baseline.py
    test, train, test_idx, shot_idx = bl.load_gsm8k(max(a.n_time, 1), a.seed)
    fewshot = bl.build_fewshot(train, shot_idx)
    t0 = time.perf_counter()
    fs_text, comp_info = bl.compress_fewshot(fewshot, a.rate, lingua)
    compress_s = time.perf_counter() - t0

    t0 = time.perf_counter()
    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=torch.bfloat16)
    model.to(a.device).eval()
    load_s = time.perf_counter() - t0

    fewshot_msgs = []
    if a.chat_template:
        if not getattr(tok, "chat_template", None):
            sys.exit("BLOCKED: this tokenizer has no chat_template.")
        fewshot_msgs, _ = bl.fewshot_to_messages(fs_text)

    per_q, gen_tokens, prompt_tokens = [], [], []
    for i in test_idx[: a.n_time]:
        q = test[i]["question"]
        if a.chat_template:
            prompt = tok.apply_chat_template(fewshot_msgs + [{"role": "user", "content": q}],
                                             tokenize=False, add_generation_prompt=True)
            ids = tok(prompt, return_tensors="pt", add_special_tokens=False).to(a.device)
        else:
            ids = tok(f"{fs_text}\n\nQuestion: {q}\nAnswer:", return_tensors="pt").to(a.device)
        t0 = time.perf_counter()
        with torch.no_grad():
            out = model.generate(**ids, max_new_tokens=a.max_new_tokens, do_sample=False,
                                 pad_token_id=tok.eos_token_id)
        per_q.append(time.perf_counter() - t0)
        gen_tokens.append(int(out.shape[1] - ids["input_ids"].shape[1]))
        prompt_tokens.append(int(ids["input_ids"].shape[1]))
        print(f"  q{len(per_q)}: {per_q[-1]:.1f}s  prompt={prompt_tokens[-1]} tok  generated={gen_tokens[-1]} tok", flush=True)

    warm, timed = per_q[0], per_q[1:]
    mean = statistics.mean(timed)
    sd = statistics.stdev(timed) if len(timed) > 1 else 0.0
    toks = sum(gen_tokens[1:])
    tps = toks / sum(timed) if sum(timed) else None
    one_run_s = mean * a.n_full + compress_s
    res = {
        "model": a.model, "tag": a.tag, "device": a.device, "threads": a.threads or "torch default",
        "rate": a.rate, "chat_template": a.chat_template, "n_timed": len(timed), "n_full_projected": a.n_full,
        "first_question_s_warmup": warm, "mean_s_per_question": mean, "stdev_s": sd,
        "min_s": min(timed), "max_s": max(timed),
        "prompt_tokens_mean": statistics.mean(prompt_tokens), "generated_tokens_mean": statistics.mean(gen_tokens[1:]),
        "generation_tokens_per_s_incl_prefill": tps,
        "model_load_s": load_s, "llmlingua_compress_s": compress_s,
        "projected_one_run_s": one_run_s, "projected_one_run_h": one_run_s / 3600,
        "projected_grid_h_this_model": one_run_s * a.runs_planned / 3600 + load_s * a.runs_planned / 3600,
        "projection_method": "mean_s_per_question * n_full + compression time; model load added once per run; "
                             "straight-line, ignores question-length variation beyond the sampled spread",
        "caveat": f"based on {len(timed)} timed questions; the spread above shows how much that varies",
        "cmdline": " ".join(sys.argv), "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    out_dir = Path(a.out_dir); out_dir.mkdir(exist_ok=True)
    p = out_dir / f"timing_{a.tag}{'-chat' if a.chat_template else ''}_rate{a.rate}.json"
    p.write_text(json.dumps(res, indent=2))
    print()
    print(f"mean {mean:.1f}s/question (sd {sd:.1f}, range {min(timed):.1f}-{max(timed):.1f}, {len(timed)} timed)")
    print(f"projected one run of {a.n_full}: {one_run_s/3600:.2f} h")
    print(f"projected {a.runs_planned} runs for this model (incl. load each time): {res['projected_grid_h_this_model']:.2f} h")
    print("wrote", p)


if __name__ == "__main__":
    main()
