#!/usr/bin/env python3
"""bench_tps.py : tokens/sec benchmark for the TRANSFORMERS engine (D7).

Fixed batch size, prompt length and output length. Reports mean and spread over
repeated runs after warm-up. Writes results/bench_<model>_<engine>.json.

IMPORTANT: the BitNet model card says the standard transformers path gives NO
speed or energy gain. This script measures that path honestly; it does NOT
represent BitNet's efficiency. For bitnet.cpp, use bench_bitnetcpp.sh.
Never compare tokens/sec across engines as if like for like.

Usage:
  python bench_tps.py --model microsoft/bitnet-b1.58-2B-4T --tag bitnet --device cpu
  python bench_tps.py --model Qwen/Qwen2.5-1.5B-Instruct   --tag qwen   --device cpu
"""
import argparse, json, statistics, sys, time, platform
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--tag", required=True, help="short name used in the output file")
    ap.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--prompt-len", type=int, default=256)
    ap.add_argument("--new-tokens", type=int, default=128)
    ap.add_argument("--warmup", type=int, default=1)
    ap.add_argument("--runs", type=int, default=5)
    ap.add_argument("--threads", type=int, default=0, help="torch CPU threads (0 = default)")
    ap.add_argument("--out-dir", default="results")
    a = ap.parse_args()

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    if a.threads:
        torch.set_num_threads(a.threads)
    torch.manual_seed(0)

    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=torch.bfloat16)
    model.to(a.device).eval()

    # Fixed-length synthetic prompt: same token ids every run, exact length.
    vocab = model.get_input_embeddings().num_embeddings
    g = torch.Generator().manual_seed(0)
    ids = torch.randint(10, min(vocab, 30000), (a.batch, a.prompt_len), generator=g).to(a.device)
    attn = torch.ones_like(ids)

    def one_run():
        if a.device == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.no_grad():
            out = model.generate(input_ids=ids, attention_mask=attn,
                                 max_new_tokens=a.new_tokens, min_new_tokens=a.new_tokens,
                                 do_sample=False, pad_token_id=tok.eos_token_id)
        if a.device == "cuda":
            torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        gen = out.shape[1] - a.prompt_len
        return dt, gen * a.batch

    for _ in range(a.warmup):
        one_run()
    tps = []
    for _ in range(a.runs):
        dt, ntok = one_run()
        tps.append(ntok / dt)

    res = {
        "model": a.model, "engine": "transformers", "device": a.device,
        "batch": a.batch, "prompt_len": a.prompt_len, "new_tokens": a.new_tokens,
        "runs": a.runs, "tps_runs": tps,
        "tps_mean": statistics.mean(tps),
        "tps_stdev": statistics.stdev(tps) if len(tps) > 1 else 0.0,
        "note": "includes prefill; measures the transformers path only",
        "torch": torch.__version__, "platform": platform.platform(),
        "cmdline": " ".join(sys.argv),
    }
    out = Path(a.out_dir); out.mkdir(exist_ok=True)
    p = out / f"bench_{a.tag}_transformers_{a.device}.json"
    p.write_text(json.dumps(res, indent=2))
    print(f"{a.tag}: {res['tps_mean']:.2f} +/- {res['tps_stdev']:.2f} tok/s  -> {p}")


if __name__ == "__main__":
    main()
