#!/usr/bin/env python3
"""D0 runtime and capability check. Records facts; never assumes them.

Writes:
  results/licences.json         (model-card licence field per repo)
  results/llmlingua_models.json (existence + on-disk size of both LLMLingua-2 models)
  results/runtime_check.json    (can each engine generate with each model?)
  results/chat_template_check.json (tokenizer-only: has template? renders few-shot turns in order?)

Usage:
  python d0_check.py --engines transformers
  python d0_check.py --engines transformers vllm
  python d0_check.py --skip-generation      # licences and sizes only, no model loading
Every failure is recorded with its exact error text. Nothing is swallowed.
"""
import argparse, json, time, traceback, sys
from pathlib import Path
from huggingface_hub import HfApi

MODELS = {
    "bitnet": "microsoft/bitnet-b1.58-2B-4T",
    "qwen": "Qwen/Qwen2.5-1.5B-Instruct",
}
LLMLINGUA = [
    "microsoft/llmlingua-2-xlm-roberta-large-meetingbank",
    "microsoft/llmlingua-2-bert-base-multilingual-cased-meetingbank",
]
OTHER_REPOS = {"bitnet_bf16": "microsoft/bitnet-b1.58-2B-4T-bf16",
               "bitnet_gguf": "microsoft/bitnet-b1.58-2B-4T-gguf"}
PROMPT = ("Natalia sold clips to 48 of her friends in April, and then she sold half "
          "as many in May. How many clips did she sell altogether? Answer:")
OUT = Path("results"); OUT.mkdir(exist_ok=True)


def write(name, obj):
    (OUT / name).write_text(json.dumps(obj, indent=2, default=str))


def repo_info(api, rid):
    try:
        info = api.model_info(rid, files_metadata=True)
        size = sum((s.size or 0) for s in info.siblings)
        lic = info.card_data.license if info.card_data else None
        return {"exists": True, "license_field": lic, "sha": info.sha,
                "total_bytes": size, "total_gb": size / 1e9}
    except Exception as e:
        return {"exists": False, "error": f"{type(e).__name__}: {e}"}


def try_transformers(rid):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(rid)
    m = AutoModelForCausalLM.from_pretrained(rid, torch_dtype=torch.bfloat16)
    ids = tok(PROMPT, return_tensors="pt")
    out = m.generate(**ids, max_new_tokens=32, do_sample=False)
    text = tok.decode(out[0][ids["input_ids"].shape[-1]:], skip_special_tokens=True)
    return {"ok": True, "seconds": time.time() - t0, "sample_output": text}


def try_vllm(rid):
    from vllm import LLM, SamplingParams
    t0 = time.time()
    llm = LLM(model=rid, dtype="bfloat16")
    res = llm.generate([PROMPT], SamplingParams(max_tokens=32, temperature=0))
    return {"ok": True, "seconds": time.time() - t0,
            "sample_output": res[0].outputs[0].text}


def check_chat_template(rid):
    """Does the tokenizer ship a chat template, and does it render the structure that
    baseline.py --chat-template builds (prior user/assistant turns + a final user turn)?
    Loads the TOKENIZER only (no weights)."""
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(rid)
    tmpl = getattr(tok, "chat_template", None)
    info = {"has_chat_template": bool(tmpl)}
    if not tmpl:
        info["ok"] = False
        info["note"] = "no chat_template; baseline.py --chat-template will refuse to run"
        return info
    msgs = [
        {"role": "user", "content": "FEWSHOT_Q1"},
        {"role": "assistant", "content": "FEWSHOT_A1"},
        {"role": "user", "content": "TEST_QUESTION"},
    ]
    try:
        text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    except Exception as e:
        info.update(ok=False, error=f"{type(e).__name__}: {e}")
        return info
    info["rendered"] = text
    info["all_turns_present"] = all(m["content"] in text for m in msgs)
    # Order check: few-shot answer must come before the test question.
    info["order_ok"] = text.find("FEWSHOT_A1") < text.find("TEST_QUESTION")
    info["ok"] = bool(info["all_turns_present"] and info["order_ok"])
    return info


ENGINES = {"transformers": try_transformers, "vllm": try_vllm}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--engines", nargs="+", default=["transformers"], choices=list(ENGINES))
    ap.add_argument("--skip-generation", action="store_true")
    args = ap.parse_args()

    api = HfApi()
    all_repos = {**MODELS, **OTHER_REPOS,
                 **{f"llmlingua_{i}": r for i, r in enumerate(LLMLINGUA)}}
    write("licences.json", {k: {"repo": r, **repo_info(api, r)} for k, r in all_repos.items()})
    write("llmlingua_models.json", {r: repo_info(api, r) for r in LLMLINGUA})
    print("wrote licences.json and llmlingua_models.json")

    chat = {}
    for mkey, rid in MODELS.items():
        try:
            chat[mkey] = check_chat_template(rid)
        except Exception as e:
            chat[mkey] = {"ok": False, "error": f"{type(e).__name__}: {e}"}
        print("chat template", mkey, "ok" if chat[mkey].get("ok") else "NOT OK")
    write("chat_template_check.json", {"cmdline": " ".join(sys.argv), "results": chat,
          "note": "tokenizer-only check; says nothing about answer quality in chat mode"})
    print("wrote chat_template_check.json")

    if args.skip_generation:
        return
    runtime = {}
    for mkey, rid in MODELS.items():
        runtime[mkey] = {}
        for eng in args.engines:
            try:
                runtime[mkey][eng] = ENGINES[eng](rid)
            except Exception as e:
                runtime[mkey][eng] = {"ok": False, "error": f"{type(e).__name__}: {e}",
                                      "trace_tail": traceback.format_exc()[-800:]}
            print(mkey, eng, "ok" if runtime[mkey][eng]["ok"] else "FAILED")
    write("runtime_check.json", {"cmdline": " ".join(sys.argv), "results": runtime,
          "note": "bitnet.cpp is NOT tested here; test it by hand per its README."})
    print("wrote runtime_check.json")


if __name__ == "__main__":
    main()
