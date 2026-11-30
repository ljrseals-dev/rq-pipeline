#!/usr/bin/env python3
"""baseline.py : GSM8K harness with optional LLMLingua-2 compression of the FEW-SHOT block (D2).

Design rules (from MASTER_PROMPT_v5):
  * 200 GSM8K test samples, fixed seed, IDs saved to results/samples.json.
  * Compress ONLY the few-shot demonstrations. The test question is never compressed.
  * rate=1.0 means no compression (uncompressed baseline).
  * Engine = transformers (the path D0 can verify). For bitnet.cpp, use its own tooling.
  * Every run writes a self-describing JSON. Nothing is estimated.

LLMLingua-2 API per the microsoft/LLMLingua README:
    PromptCompressor(model_name=..., use_llmlingua2=True)
    .compress_prompt(prompt, rate=0.33, force_tokens=[...])
`force_reserve_digit=True` is NOT shown in that README; it is tried first and, if the
installed version rejects it, the run falls back to force_tokens-only and RECORDS that.

Chat-template mode (--chat-template): few-shot examples become prior user/assistant turns and the
test question is the final user turn, raw. Results are tagged '<tag>-chat' so they never overwrite
plain runs. Compare the two modes before choosing one for the whole grid; do not mix them in a ranking.

Usage:
  python baseline.py --model microsoft/bitnet-b1.58-2B-4T --tag bitnet --rate 1.0
  python baseline.py --model microsoft/bitnet-b1.58-2B-4T --tag bitnet --rate 0.5 \
      --lingua microsoft/llmlingua-2-bert-base-multilingual-cased-meetingbank
"""
import argparse, json, random, re, sys, time
from pathlib import Path

LINGUA_IDS = {
    "bert": "microsoft/llmlingua-2-bert-base-multilingual-cased-meetingbank",
    "xlmr": "microsoft/llmlingua-2-xlm-roberta-large-meetingbank",
}
OPERATOR_TOKENS = ["+", "-", "*", "/", "=", "%", "$", "\n", "?"]
N_SHOT = 8


def load_gsm8k(n, seed):
    from datasets import load_dataset
    test = load_dataset("openai/gsm8k", "main", split="test")
    train = load_dataset("openai/gsm8k", "main", split="train")
    rng = random.Random(seed)
    test_idx = sorted(rng.sample(range(len(test)), n))
    shot_idx = rng.sample(range(len(train)), N_SHOT)
    return test, train, test_idx, shot_idx


def build_fewshot(train, shot_idx):
    parts = []
    for i in shot_idx:
        parts.append(f"Question: {train[i]['question']}\nAnswer: {train[i]['answer']}")
    return "\n\n".join(parts)


def compress_fewshot(fewshot, rate, lingua_id):
    """Returns (compressed_text, info). Only the few-shot block goes through here."""
    if rate >= 1.0:
        return fewshot, {"compressed": False}
    from llmlingua import PromptCompressor
    comp = PromptCompressor(model_name=lingua_id, use_llmlingua2=True)
    info = {"compressed": True, "lingua_model": lingua_id, "rate": rate}
    try:
        out = comp.compress_prompt(fewshot, rate=rate, force_tokens=OPERATOR_TOKENS,
                                   force_reserve_digit=True)
        info["force_reserve_digit"] = True
    except TypeError as e:
        out = comp.compress_prompt(fewshot, rate=rate, force_tokens=OPERATOR_TOKENS)
        info["force_reserve_digit"] = False
        info["force_reserve_digit_note"] = f"rejected by installed llmlingua: {e}"
    text = out["compressed_prompt"]
    info["origin_tokens"] = out.get("origin_tokens")
    info["compressed_tokens"] = out.get("compressed_tokens")
    return text, info


def fewshot_to_messages(fs_text):
    """Split the few-shot block back into Question/Answer turns.
    Works on the compressed text too, because compression keeps the 'Question:' / 'Answer:' markers
    only if LLMLingua kept them. If a marker was dropped, that turn is merged into the previous one,
    and the count of recovered turns is recorded in the output JSON so this is visible."""
    msgs, turns = [], 0
    for block in [b for b in re.split(r"\n\s*\n", fs_text) if b.strip()]:
        m = re.match(r"\s*Question:\s*(.*?)\s*Answer:\s*(.*)\Z", block, re.S)
        if m:
            msgs.append({"role": "user", "content": m.group(1).strip()})
            msgs.append({"role": "assistant", "content": m.group(2).strip()})
            turns += 1
        else:
            # Unparseable (marker lost to compression): keep the text, attach to context.
            msgs.append({"role": "user", "content": block.strip()})
    return msgs, turns


NUM = re.compile(r"-?\d[\d,]*\.?\d*")


def gold_answer(ans):
    return ans.split("####")[-1].strip().replace(",", "")


def extract_pred(text):
    # Prefer an explicit '#### N' (GSM8K format); else last number in the text.
    m = re.search(r"####\s*(-?\d[\d,]*\.?\d*)", text)
    if m:
        return m.group(1).replace(",", "")
    nums = NUM.findall(text)
    return nums[-1].replace(",", "") if nums else None


def same_number(a, b):
    try:
        return a is not None and abs(float(a) - float(b)) < 1e-6
    except ValueError:
        return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--rate", type=float, default=1.0)
    ap.add_argument("--lingua", default=LINGUA_IDS["bert"])
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-new-tokens", type=int, default=256)
    ap.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    ap.add_argument("--chat-template", action="store_true",
                    help="wrap the prompt in the model's chat template (instruct models). "
                         "Few-shot examples become prior user/assistant turns; the TEST QUESTION "
                         "stays raw in the final user turn and is never compressed.")
    ap.add_argument("--out-dir", default="results")
    a = ap.parse_args()

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    torch.manual_seed(a.seed)
    out_dir = Path(a.out_dir); out_dir.mkdir(exist_ok=True)

    test, train, test_idx, shot_idx = load_gsm8k(a.n, a.seed)
    (out_dir / "samples.json").write_text(json.dumps(
        {"seed": a.seed, "n": a.n, "test_idx": test_idx, "fewshot_train_idx": shot_idx}, indent=2))

    fewshot = build_fewshot(train, shot_idx)
    fs_text, comp_info = compress_fewshot(fewshot, a.rate, a.lingua)

    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=torch.bfloat16)
    model.to(a.device).eval()

    fewshot_msgs, recovered_turns = [], None
    if a.chat_template:
        if not getattr(tok, "chat_template", None):
            sys.exit("BLOCKED: this tokenizer has no chat_template. Run without --chat-template.")
        fewshot_msgs, recovered_turns = fewshot_to_messages(fs_text)

    fs_tokens = len(tok(fewshot)["input_ids"])
    fs_tokens_used = len(tok(fs_text)["input_ids"])

    correct, records = 0, []
    t0 = time.time()
    for k, i in enumerate(test_idx):
        q = test[i]["question"]
        gold = gold_answer(test[i]["answer"])
        # The test question is appended RAW: never compressed.
        if a.chat_template:
            msgs = fewshot_msgs + [{"role": "user", "content": q}]
            prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            ids = tok(prompt, return_tensors="pt", add_special_tokens=False).to(a.device)
        else:
            prompt = f"{fs_text}\n\nQuestion: {q}\nAnswer:"
            ids = tok(prompt, return_tensors="pt").to(a.device)
        with torch.no_grad():
            out = model.generate(**ids, max_new_tokens=a.max_new_tokens, do_sample=False,
                                 pad_token_id=tok.eos_token_id)
        gen = tok.decode(out[0][ids["input_ids"].shape[-1]:], skip_special_tokens=True)
        # Stop at the next "Question:" so the model's self-continuation is ignored.
        gen = gen.split("\nQuestion:")[0]
        pred = extract_pred(gen)
        ok = same_number(pred, gold)
        correct += int(ok)
        records.append({"idx": i, "gold": gold, "pred": pred, "ok": ok})
        if (k + 1) % 10 == 0:
            print(f"{k+1}/{len(test_idx)} acc so far {correct/(k+1):.3f}", flush=True)

    n = len(test_idx)
    acc = correct / n
    se = (acc * (1 - acc) / n) ** 0.5
    res = {
        "model": a.model, "tag": a.tag + ("-chat" if a.chat_template else ""), "engine": "transformers", "device": a.device,
        "rate": a.rate, "lingua_model": a.lingua if a.rate < 1.0 else None,
        "gsm8k_acc": acc, "n": n, "std_err": se,
        "fewshot_tokens_original": fs_tokens, "fewshot_tokens_used": fs_tokens_used,
        "token_reduction_ratio": (fs_tokens / fs_tokens_used) if fs_tokens_used else None,
        "compression": comp_info, "n_shot": N_SHOT, "seed": a.seed,
        "chat_template": a.chat_template, "fewshot_turns_recovered": recovered_turns,
        "wall_s": time.time() - t0, "cmdline": " ".join(sys.argv),
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "per_sample": records,
    }
    # Chat-template runs get a DIFFERENT tag so they never overwrite a plain run and
    # objectives.py ranks them as separate entries (give each its own --size-source).
    file_tag = a.tag + ("-chat" if a.chat_template else "")
    name = f"baseline_{file_tag}_rate{a.rate}"
    if a.rate < 1.0:
        name += "_" + ("bert" if "bert" in a.lingua else "xlmr")
    p = out_dir / f"{name}.json"
    p.write_text(json.dumps(res, indent=2))
    print(f"{a.tag} rate={a.rate}: acc={acc:.3f} +/- {se:.3f} (n={n}) -> {p}")
    if acc < 0.05:
        print("WARNING: accuracy near zero. Per MASTER_PROMPT_v5, do not rank on a collapsed baseline.")


if __name__ == "__main__":
    main()
