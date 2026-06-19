import json
import os
import re
from pathlib import Path

import pandas as pd

ROOT = Path(f"/scratch/{os.environ['USER']}/qwen_quant")
RESULTS = ROOT / "results"
LOGS = ROOT / "logs"
OUT = RESULTS / "summary_vllm_big_mc.csv"

ORDER = {
    "qwen3_0_6b_bf16_big_mc": 1,
    "qwen3_1_7b_bf16_big_mc": 2,
    "qwen3_4b_bf16_big_mc": 3,
    "qwen3_8b_bf16_big_mc": 4,
    "qwen3_14b_bf16_big_mc": 5,
    "qwen3_4b_awq_big_mc": 6,
    "qwen3_8b_awq_big_mc": 7,
    "qwen3_14b_awq_big_mc": 8,
}

def model_short(name):
    if "0_6b" in name:
        return "Qwen3-0.6B"
    if "1_7b" in name:
        return "Qwen3-1.7B"
    if "14b" in name:
        return "Qwen3-14B"
    if "8b" in name:
        return "Qwen3-8B"
    if "4b" in name:
        return "Qwen3-4B"
    return name

def parse_gpu_usage(path):
    mx_used = None
    mx_total = None
    mx_util = None

    if not path.exists():
        return None, None, None

    with open(path, errors="ignore") as f:
        for line in f:
            if "timestamp" in line or "memory.used" in line:
                continue

            parts = [x.strip() for x in line.split(",")]
            if len(parts) < 5:
                continue

            used_m = re.search(r"(\d+)", parts[2])
            total_m = re.search(r"(\d+)", parts[3])
            util_m = re.search(r"(\d+)", parts[4])

            if used_m:
                used = int(used_m.group(1))
                mx_used = used if mx_used is None else max(mx_used, used)

            if total_m:
                total = int(total_m.group(1))
                mx_total = total if mx_total is None else max(mx_total, total)

            if util_m:
                util = int(util_m.group(1))
                mx_util = util if mx_util is None else max(mx_util, util)

    used_gb = mx_used / 1024 if mx_used is not None else None
    total_gb = mx_total / 1024 if mx_total is not None else None

    return used_gb, total_gb, mx_util

def find_loading_vram(name):
    best = None

    for p in LOGS.glob("vllm_big_mc_*_*.out"):
        try:
            s = p.read_text(errors="ignore")
        except OSError:
            continue

        if f"NAME={name}" not in s and f'"name": "{name}"' not in s:
            continue

        vals = re.findall(r"Model loading took ([0-9.]+) GiB", s)
        for v in vals:
            x = float(v)
            best = x if best is None else max(best, x)

    return best

def sample_stats(samples):
    pred_cnt = {c: 0 for c in "ABCD"}
    ans_cnt = {c: 0 for c in "ABCD"}
    margin_sum = 0.0
    margin_n = 0

    for s in samples:
        pred = str(s.get("prediction", "")).strip().upper()
        ans = str(s.get("answer", "")).strip().upper()

        if pred in pred_cnt:
            pred_cnt[pred] += 1
        if ans in ans_cnt:
            ans_cnt[ans] += 1

        scores = s.get("scores")
        if isinstance(scores, dict):
            vals = []
            for c in "ABCD":
                try:
                    vals.append(float(scores.get(c, float("-inf"))))
                except (TypeError, ValueError):
                    vals.append(float("-inf"))

            vals = sorted(vals, reverse=True)
            if len(vals) >= 2 and vals[0] != float("-inf") and vals[1] != float("-inf"):
                margin_sum += vals[0] - vals[1]
                margin_n += 1

    avg_margin = margin_sum / margin_n if margin_n else None

    return pred_cnt, ans_cnt, avg_margin

rows = []

for p in sorted(RESULTS.glob("qwen3_*_big_mc/result.json")):
    with open(p) as f:
        x = json.load(f)

    name = x.get("name", p.parent.name)
    samples = x.get("samples", [])

    gpu_used, gpu_total, gpu_util = parse_gpu_usage(p.parent / "gpu_usage.csv")
    loading_vram = find_loading_vram(name)
    pred_cnt, ans_cnt, avg_margin = sample_stats(samples)

    rows.append({
        "order": ORDER.get(name, 999),
        "name": name,
        "model_short": model_short(name),
        "quant": x.get("quant") or "none",
        "dtype": x.get("dtype"),
        "accuracy": x.get("accuracy"),
        "correct": x.get("correct"),
        "n": x.get("n"),
        "missing": x.get("missing"),
        "items_per_sec": x.get("items_per_sec"),
        "eval_time_sec": x.get("eval_time_sec", x.get("gen_time_sec")),
        "load_time_sec": x.get("load_time_sec"),
        "avg_latency_sec_per_prompt": x.get("avg_latency_sec_per_prompt"),
        "total_out_tokens": x.get("total_out_tokens"),
        "out_tokens_per_sec": x.get("out_tokens_per_sec"),
        "disk_size_gb": x.get("disk_size_gb"),
        "model_loading_vram_gib": loading_vram,
        "nvidia_smi_peak_vram_gb": gpu_used,
        "gpu_total_gb": gpu_total,
        "max_gpu_util_percent": gpu_util,
        "avg_logprob_margin": avg_margin,
        "pred_A": pred_cnt["A"],
        "pred_B": pred_cnt["B"],
        "pred_C": pred_cnt["C"],
        "pred_D": pred_cnt["D"],
        "answer_A": ans_cnt["A"],
        "answer_B": ans_cnt["B"],
        "answer_C": ans_cnt["C"],
        "answer_D": ans_cnt["D"],
        "result_path": str(p),
    })

df = pd.DataFrame(rows)

if not df.empty:
    df = df.sort_values(["order", "name"])
    df = df.drop(columns=["order"])

RESULTS.mkdir(parents=True, exist_ok=True)
df.to_csv(OUT, index=False)

pd.set_option("display.max_columns", None)
pd.set_option("display.width", 260)
pd.set_option("display.max_colwidth", 100)

print(df.to_string(index=False))
print()
print("saved:", OUT)
