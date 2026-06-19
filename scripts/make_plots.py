import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "summary_vllm_big_mc.csv"
PLOTS = ROOT / "plots"
PLOTS.mkdir(exist_ok=True)

df = pd.read_csv(DATA)

def size_num(name):
    if "0_6b" in name:
        return 0.6
    if "1_7b" in name:
        return 1.7
    if "4b" in name:
        return 4
    if "8b" in name:
        return 8
    if "14b" in name:
        return 14
    return None

df["size_b"] = df["name"].apply(size_num)
df["kind"] = df["quant"].apply(lambda x: "bf16" if x == "none" else "AWQ Marlin")
df = df.sort_values("size_b")

def plot_metric(metric, ylabel, filename):
    plt.figure(figsize=(7, 4.5))
    for kind, g in df.groupby("kind"):
        plt.plot(g["size_b"], g[metric], marker="o", label=kind)
    plt.xlabel("Model size, billions of parameters")
    plt.ylabel(ylabel)
    plt.title(ylabel + " vs model size")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(PLOTS / filename, dpi=180)
    plt.close()

plot_metric("accuracy", "Accuracy", "accuracy_vs_size.png")
plot_metric("disk_size_gb", "Disk size, GB", "disk_size_vs_size.png")
plot_metric("model_loading_vram_gib", "Model loading VRAM, GiB", "model_vram_vs_size.png")
plot_metric("items_per_sec", "MC items/sec", "speed_vs_size.png")

print("saved plots to", PLOTS)
