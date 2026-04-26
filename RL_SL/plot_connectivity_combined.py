"""
Combined connectivity OOD figure for G1:
All 4 BA connectivity levels (m=1,2,3,4) on one plot.
Left panel  : RL agent lines for all m values (show robustness)
Right panel : RL vs DiSNet vs MODNN for m=2 (in-distribution reference)
              overlaid with RL lines for m=1,3,4 (OOD)
"""
import os, sys, json
os.chdir(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ".")

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.lines as mlines
from pathlib import Path

OUT_DIR = Path("plots/connectivity_gnn_G1_combined")
OUT_DIR.mkdir(parents=True, exist_ok=True)

RESULT_FILES = {
    1: "results/G1_connectivity_ba_m1.json",
    2: "results/G1_connectivity_ba_m2.json",
    3: "results/G1_connectivity_ba_m3.json",
    4: "results/G1_connectivity_ba_m4.json",
}

# Colours for m values
M_COLORS  = {1: "#E85252", 2: "#4C72B0", 3: "#55A868", 4: "#DD8452"}
M_STYLES  = {1: "--", 2: "-", 3: "-.", 4: ":"}
M_LABELS  = {1: "m=1  (sparse, OOD)",
             2: "m=2  (training distribution)",
             3: "m=3  (denser, OOD)",
             4: "m=4  (densest, OOD)"}

# ── Load per-graph data from JSONs ──
def load_per_size(path):
    """Returns dict: n_nodes → (rl_mean, rl_std, dis_mean, dis_std, mod_mean, mod_std)"""
    d = json.load(open(path))
    per_graph = d.get("per_graph", {})
    from collections import defaultdict
    buckets = defaultdict(lambda: {"rl": [], "dis": [], "mod": []})
    for g, vals in per_graph.items():
        n = vals.get("n_nodes")
        if n is None:
            continue
        buckets[n]["rl"].append(vals["rl"])
        if vals.get("disnet"):
            buckets[n]["dis"].append(vals["disnet"])
        if vals.get("modnn"):
            buckets[n]["mod"].append(vals["modnn"])
    result = {}
    for n, v in sorted(buckets.items()):
        result[n] = {
            "rl_mean":  np.mean(v["rl"]),
            "rl_std":   np.std(v["rl"]),
            "dis_mean": np.mean(v["dis"]) if v["dis"] else None,
            "dis_std":  np.std(v["dis"])  if v["dis"] else None,
            "mod_mean": np.mean(v["mod"]) if v["mod"] else None,
            "mod_std":  np.std(v["mod"])  if v["mod"] else None,
        }
    return result

data = {m: load_per_size(p) for m, p in RESULT_FILES.items()}

# ── Figure: two panels ──
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.5), sharey=False)
fig.suptitle("G1 Agent — Connectivity Generalisation  (BA graphs, varying m)",
             fontsize=13, fontweight="bold")

# ── Panel 1: RL agent only, all 4 m values ──
for m, d in data.items():
    sizes = sorted(d.keys())
    rl_means = [d[n]["rl_mean"] for n in sizes]
    rl_stds  = [d[n]["rl_std"]  for n in sizes]
    ax1.plot(sizes, rl_means, color=M_COLORS[m], linestyle=M_STYLES[m],
             linewidth=2.2, marker="o", markersize=5, label=M_LABELS[m])

ax1.set_xlabel("Number of nodes", fontsize=11)
ax1.set_ylabel("Mean inference latency (s)", fontsize=11)
ax1.set_title("SPARL across connectivity levels\n(trained on m=2 only)",
              fontsize=11, fontweight="bold")
ax1.legend(fontsize=9, framealpha=0.9)
ax1.set_ylim(bottom=0)
ax1.grid(True, alpha=0.35)
ax1.set_xticks(sorted(data[2].keys()))

# ── Panel 2: RL (all m) vs DiSNet & MODNN (m=2 reference) ──
# Baselines from m=2
d2 = data[2]
sizes2 = sorted(d2.keys())
dis_means = [d2[n]["dis_mean"] for n in sizes2 if d2[n]["dis_mean"] is not None]
dis_stds  = [d2[n]["dis_std"]  for n in sizes2 if d2[n]["dis_mean"] is not None]
mod_means = [d2[n]["mod_mean"] for n in sizes2 if d2[n]["mod_mean"] is not None]
mod_stds  = [d2[n]["mod_std"]  for n in sizes2 if d2[n]["mod_mean"] is not None]
dis_sizes = [n for n in sizes2 if d2[n]["dis_mean"] is not None]
mod_sizes = [n for n in sizes2 if d2[n]["mod_mean"] is not None]

ax2.plot(dis_sizes, dis_means, color="#2CA02C", linestyle="-", linewidth=2.2,
         marker="s", markersize=5, label="DiSNet  (m=2)")
ax2.plot(mod_sizes, mod_means, color="#FF7F0E", linestyle="-", linewidth=2.2,
         marker="^", markersize=5, label="MODNN  (m=2)")

# RL lines for all m
for m, d in data.items():
    sizes = sorted(d.keys())
    rl_means = [d[n]["rl_mean"] for n in sizes]
    ax2.plot(sizes, rl_means, color=M_COLORS[m], linestyle=M_STYLES[m],
             linewidth=2.0, marker="o", markersize=4,
             label=f"SPARL {M_LABELS[m]}")

ax2.set_xlabel("Number of nodes", fontsize=11)
ax2.set_ylabel("Mean inference latency (s)", fontsize=11)
ax2.set_title("SPARL vs DiSNet & MODNN\n(baselines on m=2 reference)",
              fontsize=11, fontweight="bold")
ax2.legend(fontsize=8.5, framealpha=0.9, ncol=1)
ax2.set_ylim(bottom=0)
ax2.grid(True, alpha=0.35)
ax2.set_xticks(sorted(data[2].keys()))

plt.tight_layout()
for fmt in ["pdf", "png"]:
    out = OUT_DIR / f"connectivity_combined.{fmt}"
    fig.savefig(out, dpi=180, bbox_inches="tight")
    print(f"Saved → {out}")
plt.close(fig)

# ── Single clean panel: RL only, all m ── (most compact for PP)
fig2, ax = plt.subplots(figsize=(7.5, 5))
for m, d in data.items():
    sizes = sorted(d.keys())
    rl_means = [d[n]["rl_mean"] for n in sizes]
    rl_stds  = [d[n]["rl_std"]  for n in sizes]
    ax.plot(sizes, rl_means, color=M_COLORS[m], linestyle=M_STYLES[m],
            linewidth=2.4, marker="o", markersize=6, label=M_LABELS[m])
ax.set_xlabel("Number of nodes", fontsize=12)
ax.set_ylabel("Mean inference latency (s)", fontsize=12)
ax.set_title("G1 Agent — Connectivity OOD Generalisation\n"
             "(trained on m=2 only, tested on m=1–4)",
             fontsize=12, fontweight="bold")
ax.legend(fontsize=10, framealpha=0.9)
ax.set_ylim(bottom=0)
ax.grid(True, alpha=0.35)
ax.set_xticks(sorted(data[2].keys()))
plt.tight_layout()
for fmt in ["pdf", "png"]:
    out = OUT_DIR / f"connectivity_rl_only.{fmt}"
    fig2.savefig(out, dpi=180, bbox_inches="tight")
    print(f"Saved → {out}")
plt.close(fig2)

print("\nDone.")
