import argparse
import json
import os
import re
import time
from pathlib import Path

import torch
from vllm import LLM, SamplingParams

def read_jsonl(path):
    a = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                a.append(json.loads(line))
    return a

def make_prompt(x):
    q = x["question"]
    c = x["choices"]
    return (
        "Choose the correct answer.\n"
        "Return only one letter: A, B, C, or D.\n\n"
        f"Question: {q}\n"
        f"A. {c[0]}\n"
        f"B. {c[1]}\n"
        f"C. {c[2]}\n"
        f"D. {c[3]}\n"
        "Answer:"
    )

def get_logprob_value(obj):
    if obj is None:
        return None
    if isinstance(obj, float):
        return obj
    if hasattr(obj, "logprob"):
        return obj.logprob
    if isinstance(obj, dict) and "logprob" in obj:
        return obj["logprob"]
    return None

def get_decoded_token(obj):
    if obj is None:
        return ""
    if hasattr(obj, "decoded_token"):
        return obj.decoded_token or ""
    if isinstance(obj, dict):
        return obj.get("decoded_token") or ""
    return ""

def letter_token_ids(tokenizer, ch):
    ids = set()
    variants = [ch, " " + ch, "\n" + ch]
    for s in variants:
        try:
            t = tokenizer.encode(s, add_special_tokens=False)
        except TypeError:
            t = tokenizer.encode(s)
        if len(t) == 1:
            ids.add(t[0])
    return ids

def score_letters(logprob_dict, tokenizer, cand_ids):
    scores = {c: float("-inf") for c in "ABCD"}

    for c in "ABCD":
        for tid in cand_ids[c]:
            if tid in logprob_dict:
                val = get_logprob_value(logprob_dict[tid])
                if val is not None:
                    scores[c] = max(scores[c], val)

    for tid, obj in logprob_dict.items():
        dec = get_decoded_token(obj).strip().upper()
        if dec in scores:
            val = get_logprob_value(obj)
            if val is not None:
                scores[dec] = max(scores[dec], val)

    return scores

def dir_size(path):
    total = 0
    for root, dirs, files in os.walk(path):
        for name in files:
            try:
                total += os.path.getsize(os.path.join(root, name))
            except OSError:
                pass
    return total

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--name", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--bench", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--dtype", default="bfloat16")
    p.add_argument("--quant", default="")
    p.add_argument("--tp", type=int, default=1)
    p.add_argument("--gpu-memory-utilization", type=float, default=0.90)
    p.add_argument("--max-model-len", type=int, default=4096)
    args = p.parse_args()

    items = read_jsonl(args.bench)
    prompts = [make_prompt(x) for x in items]

    kw = {
        "model": args.model,
        "tokenizer": args.model,
        "dtype": args.dtype,
        "trust_remote_code": True,
        "tensor_parallel_size": args.tp,
        "gpu_memory_utilization": args.gpu_memory_utilization,
        "max_model_len": args.max_model_len,
    }
    if args.quant:
        kw["quantization"] = args.quant

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    t0 = time.time()
    llm = LLM(**kw)
    load_time = time.time() - t0

    tokenizer = llm.get_tokenizer()
    cand_ids = {c: letter_token_ids(tokenizer, c) for c in "ABCD"}

    print("candidate token ids:")
    for c in "ABCD":
        print(c, sorted(cand_ids[c]))

    params = SamplingParams(
        temperature=0.0,
        max_tokens=1,
        logprobs=20,
    )

    torch.cuda.reset_peak_memory_stats()
    t1 = time.time()
    outs = llm.generate(prompts, params)
    eval_time = time.time() - t1

    rows = []
    good = 0
    missing = 0
    total_out_tokens = 0

    for x, o in zip(items, outs):
        ans = x["answer"].strip().upper()

        lp = None
        if o.outputs and o.outputs[0].logprobs:
            lp = o.outputs[0].logprobs[0]

        raw = o.outputs[0].text if o.outputs else ""
        total_out_tokens += len(o.outputs[0].token_ids) if o.outputs else 0

        if lp is None:
            scores = {c: float("-inf") for c in "ABCD"}
            pred = ""
            missing += 1
        else:
            scores = score_letters(lp, tokenizer, cand_ids)
            pred = max(scores, key=lambda c: scores[c])
            if scores[pred] == float("-inf"):
                pred = ""
                missing += 1

        ok = int(pred == ans)
        good += ok

        rows.append({
            "id": x["id"],
            "answer": ans,
            "prediction": pred,
            "raw": raw,
            "ok": ok,
            "scores": scores,
        })

    res = {
        "name": args.name,
        "model": args.model,
        "dtype": args.dtype,
        "quant": args.quant,
        "tp": args.tp,
        "n": len(items),
        "correct": good,
        "accuracy": good / len(items) if items else 0,
        "missing": missing,
        "load_time_sec": load_time,
        "gen_time_sec": eval_time,
        "eval_time_sec": eval_time,
        "items_per_sec": len(items) / eval_time if eval_time > 0 else 0,
        "total_out_tokens": total_out_tokens,
        "out_tokens_per_sec": total_out_tokens / eval_time if eval_time > 0 else 0,
        "avg_latency_sec_per_prompt": eval_time / len(items) if items else 0,
        "peak_alloc_vram_gb": torch.cuda.max_memory_allocated() / 1024**3,
        "peak_reserved_vram_gb": torch.cuda.max_memory_reserved() / 1024**3,
        "disk_size_gb": dir_size(args.model) / 1024**3,
        "samples": rows,
    }

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(res, f, indent=2, ensure_ascii=False)

    print(json.dumps({k: v for k, v in res.items() if k != "samples"}, indent=2, ensure_ascii=False))

if __name__ == "__main__":
    main()
