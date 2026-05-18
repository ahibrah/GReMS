"""
plot_sparl_paper.py — Publication-quality plots for SPARL results.

Generates:
  1. latency_vs_size_aggregated.pdf   — latency vs N averaged across all topologies
  2. latency_vs_size_per_topology.pdf — per-topology breakdown (for appendix)
  3. speedup_vs_size.pdf              — speedup ratio vs N
  4. latency_vs_degree.pdf            — latency vs mean node degree
  5. learning_curve.pdf               — full training curve, y-clipped at 8k ms

Usage
-----
    python plot_sparl_paper.py \
        --rgg results/SPARL_K14_mod_rgg_dynamic.json \
        --ba  results/SPARL_K14_mod_ba_dynamic.json  \
        --ws  results/SPARL_K14_mod_ws_dynamic.json  \
        --er  results/SPARL_K14_mod_er_dynamic.json  \
        --out plots/paper_K14 \
        --lc  checkpoints/variable_networks_SPARL_K14/learning_curve.csv
"""

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np

# ── Style ──────────────────────────────────────────────────────────────────────
plt.rcParams.update({
    "font.family":      "serif",
    "font.size":        11,
    "axes.titlesize":   12,
    "axes.labelsize":   11,
    "xtick.labelsize":  10,
    "ytick.labelsize":  10,
    "legend.fontsize":  10,
    "lines.linewidth":  1.8,
    "lines.markersize": 6,
    "errorbar.capsize": 3,
    "figure.dpi":       150,
    "savefig.dpi":      300,
    "savefig.bbox":     "tight",
})

C_SPARL   = "#1565C0"
C_DISNET  = "#E65100"
C_MODNN   = "#2E7D32"
C_ENSPLIT = "#7B1FA2"
MARKERS   = {"SPARL": "o", "DiSNet": "s", "MoDNN": "^", "EnSplit": "D"}
TOPO_LABELS = {"rgg": "RGG", "ba": "BA", "ws": "WS", "er": "ER"}


# ─────────────────────────────────────────────────────────────────────────────
# Data helpers
# ─────────────────────────────────────────────────────────────────────────────

def load_json(path: str) -> dict:
    with open(path) as f:
        return json.load(f)


def size_table(data: dict) -> dict:
    """Return {N: {rl_mean, rl_std, disnet_mean, disnet_std, modnn_mean, modnn_std, ensplit_mean, ensplit_std}}.
    Baseline values are None for N where baselines did not produce results."""
    out = {}
    for sz, v in data["size_summary"].items():
        n = int(sz)
        out[n] = {
            "rl_mean":      v["rl_mean"],
            "rl_std":       v["rl_std"],
            "disnet_mean":  v.get("disnet_mean"),
            "disnet_std":   v.get("disnet_std"),
            "modnn_mean":   v.get("modnn_mean"),
            "modnn_std":    v.get("modnn_std"),
            "ensplit_mean": v.get("ensplit_mean"),
            "ensplit_std":  v.get("ensplit_std"),
        }
    return out


def aggregate_topologies(tables: list) -> dict:
    """Average mean/std over topology families; union of N across tables.
    Baseline entries are set to None for N where no topology produced results."""
    all_ns = sorted(set.union(*[set(t.keys()) for t in tables]))
    agg = {}
    for n in all_ns:
        rows = [t[n] for t in tables if n in t]
        if not rows:
            continue
        agg[n] = {
            "rl_mean": np.mean([r["rl_mean"] for r in rows]),
            "rl_std":  np.mean([r["rl_std"]  for r in rows]),
        }
        d_means = [r["disnet_mean"]  for r in rows if r.get("disnet_mean")  is not None]
        d_stds  = [r["disnet_std"]   for r in rows if r.get("disnet_std")   is not None]
        m_means = [r["modnn_mean"]   for r in rows if r.get("modnn_mean")   is not None]
        m_stds  = [r["modnn_std"]    for r in rows if r.get("modnn_std")    is not None]
        e_means = [r["ensplit_mean"] for r in rows if r.get("ensplit_mean") is not None]
        e_stds  = [r["ensplit_std"]  for r in rows if r.get("ensplit_std")  is not None]
        agg[n]["disnet_mean"]  = np.mean(d_means) if d_means else None
        agg[n]["disnet_std"]   = np.mean(d_stds)  if d_stds  else None
        agg[n]["modnn_mean"]   = np.mean(m_means) if m_means else None
        agg[n]["modnn_std"]    = np.mean(m_stds)  if m_stds  else None
        agg[n]["ensplit_mean"] = np.mean(e_means) if e_means else None
        agg[n]["ensplit_std"]  = np.mean(e_stds)  if e_stds  else None
    return agg


def degree_data(data: dict) -> list:
    """Per-network records: avg_degree + per-method latency."""
    records = []
    for rec in data["networks"].values():
        n     = rec.get("num_nodes")
        edges = rec.get("edges", [])
        rl    = rec.get("rl_mean_lat_ms")
        dis   = rec.get("disnet_mean_lat_ms")
        mo    = rec.get("modnn_mean_lat_ms")
        en    = rec.get("ensplit_mean_lat_ms")
        if not n or rl is None or dis is None or mo is None:
            continue
        records.append({
            "avg_deg": 2 * len(edges) / n,
            "rl": rl, "disnet": dis, "modnn": mo, "ensplit": en,
        })
    return records


def _fmt_ms(ax):
    ax.yaxis.set_major_formatter(
        mticker.FuncFormatter(lambda x, _: f"{int(x):,}"))


def _save(fig, out_dir: Path, stem: str) -> None:
    for ext in (".pdf", ".png"):
        fig.savefig(out_dir / f"{stem}{ext}")
    plt.close(fig)
    print(f"  Saved {stem}")


# ─────────────────────────────────────────────────────────────────────────────
# Plot 1 — Aggregated latency vs. N
# ─────────────────────────────────────────────────────────────────────────────

def plot_aggregated(agg: dict, out_dir: Path,
                    stem: str = "latency_vs_size_aggregated",
                    title_note: str = "averaged across RGG, BA, WS, ER") -> None:
    ns = sorted(agg.keys())
    fig, ax = plt.subplots(figsize=(6.5, 3.8))

    # SPARL: single continuous line across all N (train + OOD)
    ax.errorbar(ns,
                [agg[n]["rl_mean"] for n in ns],
                yerr=[agg[n]["rl_std"] for n in ns],
                label="SPARL", color=C_SPARL,
                marker=MARKERS["SPARL"], linestyle="-")

    # Baselines: only plot N where data exists
    ns_dis = [n for n in ns if agg[n].get("disnet_mean") is not None]
    if ns_dis:
        ax.errorbar(ns_dis,
                    [agg[n]["disnet_mean"] for n in ns_dis],
                    yerr=[agg[n]["disnet_std"] or 0 for n in ns_dis],
                    label="DiSNet", color=C_DISNET,
                    marker=MARKERS["DiSNet"], linestyle="--")
    ns_mod = [n for n in ns if agg[n].get("modnn_mean") is not None]
    if ns_mod:
        ax.errorbar(ns_mod,
                    [agg[n]["modnn_mean"] for n in ns_mod],
                    yerr=[agg[n]["modnn_std"] or 0 for n in ns_mod],
                    label="MoDNN", color=C_MODNN,
                    marker=MARKERS["MoDNN"], linestyle=":")
    ns_ens = [n for n in ns if agg[n].get("ensplit_mean") is not None]
    if ns_ens:
        ax.errorbar(ns_ens,
                    [agg[n]["ensplit_mean"] for n in ns_ens],
                    yerr=[agg[n]["ensplit_std"] or 0 for n in ns_ens],
                    label="EnSplit", color=C_ENSPLIT,
                    marker=MARKERS["EnSplit"], linestyle="-.")

    ax.set_xlabel("Number of nodes $N$")
    ax.set_ylabel("Mean inference latency (ms)")
    ax.set_title(f"Latency vs. network size\n({title_note})")
    ax.set_xticks(ns)
    ax.legend(framealpha=0.9)
    _fmt_ms(ax)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.set_xlim(ns[0] - 0.3, ns[-1] + 0.3)
    fig.tight_layout()
    _save(fig, out_dir, stem)


# ─────────────────────────────────────────────────────────────────────────────
# Plot 2 — Per-topology latency vs. N
# ─────────────────────────────────────────────────────────────────────────────

def plot_per_topology(tables: dict, out_dir: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(10, 7))
    axes = axes.flatten()
    for ax, topo in zip(axes, list(tables.keys())):
        tbl = tables[topo]
        ns  = sorted(tbl.keys())

        # SPARL: single continuous line across all N
        ax.errorbar(ns,
                    [tbl[n]["rl_mean"] for n in ns],
                    yerr=[tbl[n]["rl_std"] for n in ns],
                    label="SPARL", color=C_SPARL,
                    marker=MARKERS["SPARL"], linestyle="-")

        # Baselines: only where data exists
        ns_dis = [n for n in ns if tbl[n].get("disnet_mean") is not None]
        if ns_dis:
            ax.errorbar(ns_dis,
                        [tbl[n]["disnet_mean"] for n in ns_dis],
                        yerr=[tbl[n]["disnet_std"] or 0 for n in ns_dis],
                        label="DiSNet", color=C_DISNET,
                        marker=MARKERS["DiSNet"], linestyle="--")
        ns_mod = [n for n in ns if tbl[n].get("modnn_mean") is not None]
        if ns_mod:
            ax.errorbar(ns_mod,
                        [tbl[n]["modnn_mean"] for n in ns_mod],
                        yerr=[tbl[n]["modnn_std"] or 0 for n in ns_mod],
                        label="MoDNN", color=C_MODNN,
                        marker=MARKERS["MoDNN"], linestyle=":")
        ns_ens = [n for n in ns if tbl[n].get("ensplit_mean") is not None]
        if ns_ens:
            ax.errorbar(ns_ens,
                        [tbl[n]["ensplit_mean"] for n in ns_ens],
                        yerr=[tbl[n]["ensplit_std"] or 0 for n in ns_ens],
                        label="EnSplit", color=C_ENSPLIT,
                        marker=MARKERS["EnSplit"], linestyle="-.")

        suffix = " (in-dist.)" if topo == "rgg" else " (OOD topo.)"
        ax.set_title(f"{TOPO_LABELS.get(topo, topo.upper())}{suffix}")
        ax.set_xlabel("Number of nodes $N$")
        ax.set_ylabel("Mean latency (ms)")
        ax.set_xticks(ns)
        ax.legend(framealpha=0.9, fontsize=9)
        _fmt_ms(ax)
        ax.grid(axis="y", linestyle="--", alpha=0.4)
        ax.set_xlim(ns[0] - 0.3, ns[-1] + 0.3)

    fig.suptitle("Latency vs. network size — per topology", fontsize=13)
    fig.tight_layout()
    _save(fig, out_dir, "latency_vs_size_per_topology")


# ─────────────────────────────────────────────────────────────────────────────
# Plot 3 — Speedup vs. N
# ─────────────────────────────────────────────────────────────────────────────

def plot_speedup(agg: dict, out_dir: Path,
                 stem: str = "speedup_vs_size",
                 title_note: str = "averaged across RGG, BA, WS, ER") -> None:
    # Only compute speedup for N where both baselines exist
    ns     = sorted(n for n in agg.keys()
                    if agg[n].get("disnet_mean") is not None
                    and agg[n].get("modnn_mean") is not None)
    if not ns:
        return
    su_dis = [agg[n]["disnet_mean"] / agg[n]["rl_mean"] for n in ns]
    su_mo  = [agg[n]["modnn_mean"]  / agg[n]["rl_mean"] for n in ns]
    ns_ens = [n for n in ns if agg[n].get("ensplit_mean") is not None]
    su_ens = [agg[n]["ensplit_mean"] / agg[n]["rl_mean"] for n in ns_ens]

    fig, ax = plt.subplots(figsize=(5.5, 3.8))
    ax.plot(ns, su_dis, label="vs. DiSNet",
            color=C_DISNET, marker=MARKERS["DiSNet"], linestyle="--")
    ax.plot(ns, su_mo,  label="vs. MoDNN",
            color=C_MODNN,  marker=MARKERS["MoDNN"],  linestyle=":")
    if ns_ens:
        ax.plot(ns_ens, su_ens, label="vs. EnSplit",
                color=C_ENSPLIT, marker=MARKERS["EnSplit"], linestyle="-.")
    ax.axhline(1.0, color="gray", linestyle="-", linewidth=1.0, alpha=0.6)

    ax.set_xlabel("Number of nodes $N$")
    ax.set_ylabel("Latency speedup (baseline / SPARL)")
    ax.set_title(f"SPARL speedup over baselines\n({title_note})")
    ax.set_xticks(ns)
    ax.legend(framealpha=0.9)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.set_xlim(ns[0] - 0.3, ns[-1] + 0.3)
    ax.set_ylim(bottom=0)
    fig.tight_layout()
    _save(fig, out_dir, stem)


# ─────────────────────────────────────────────────────────────────────────────
# Plot 4 — Latency vs. average node degree
# ─────────────────────────────────────────────────────────────────────────────

def plot_vs_degree(records: list, out_dir: Path) -> None:
    degs  = np.array([r["avg_deg"] for r in records])
    rl_v  = np.array([r["rl"]     for r in records])
    dis_v = np.array([r["disnet"] for r in records])
    mo_v  = np.array([r["modnn"]  for r in records])

    bins = np.linspace(degs.min(), degs.max(), 8)
    idx  = np.clip(np.digitize(degs, bins) - 1, 0, len(bins) - 2)

    centers, rl_m, rl_s, dis_m, dis_s, mo_m, mo_s = [], [], [], [], [], [], []
    for b in range(len(bins) - 1):
        mask = idx == b
        if mask.sum() < 2:
            continue
        centers.append(0.5 * (bins[b] + bins[b + 1]))
        rl_m.append(rl_v[mask].mean());   rl_s.append(rl_v[mask].std())
        dis_m.append(dis_v[mask].mean()); dis_s.append(dis_v[mask].std())
        mo_m.append(mo_v[mask].mean());   mo_s.append(mo_v[mask].std())

    en_v  = np.array([r["ensplit"] for r in records if r.get("ensplit") is not None], dtype=float)
    en_all = np.array([r.get("ensplit") for r in records], dtype=float)

    en_m, en_s = [], []
    for b in range(len(bins) - 1):
        mask = idx == b
        if mask.sum() < 2:
            en_m.append(np.nan); en_s.append(np.nan)
            continue
        vals = en_all[mask]
        valid = vals[~np.isnan(vals)]
        if len(valid) >= 2:
            en_m.append(valid.mean()); en_s.append(valid.std())
        else:
            en_m.append(np.nan); en_s.append(np.nan)
    en_m = np.array(en_m); en_s = np.array(en_s)

    fig, ax = plt.subplots(figsize=(5.5, 3.8))
    ax.errorbar(centers, rl_m,  yerr=rl_s,  label="SPARL",
                color=C_SPARL,  marker=MARKERS["SPARL"],  linestyle="-")
    ax.errorbar(centers, dis_m, yerr=dis_s, label="DiSNet",
                color=C_DISNET, marker=MARKERS["DiSNet"], linestyle="--")
    ax.errorbar(centers, mo_m,  yerr=mo_s,  label="MoDNN",
                color=C_MODNN,  marker=MARKERS["MoDNN"],  linestyle=":")
    if not np.all(np.isnan(en_m)):
        ax.errorbar(centers, en_m, yerr=en_s, label="EnSplit",
                    color=C_ENSPLIT, marker=MARKERS["EnSplit"], linestyle="-.")

    ax.set_xlabel("Mean node degree $\\bar{d}$")
    ax.set_ylabel("Mean inference latency (ms)")
    ax.set_title("Latency vs. network connectivity\n(all topologies combined)")
    ax.legend(framealpha=0.9)
    _fmt_ms(ax)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    fig.tight_layout()
    _save(fig, out_dir, "latency_vs_degree")


# ─────────────────────────────────────────────────────────────────────────────
# Plot 5 — Full learning curve, y-clipped at 8k ms, smoothed overlay
# ─────────────────────────────────────────────────────────────────────────────

def _smooth(vals: list, w: int) -> list:
    return [float(np.mean(vals[max(0, i - w // 2):min(len(vals), i + w // 2 + 1)]))
            for i in range(len(vals))]


def plot_learning_curve(csv_path: str, out_dir: Path,
                        y_clip: float = 8000.0, smooth_w: int = 9) -> None:
    rows = []
    with open(csv_path) as f:
        for row in csv.DictReader(f):
            rows.append((int(row["step"]) / 1e6, float(row["seen_lat_ms_all"])))

    steps_M  = [r[0] for r in rows]
    lats     = [r[1] for r in rows]
    smoothed = _smooth(lats, smooth_w)
    converged = float(np.mean(lats[-10:]))
    n_clipped = sum(1 for l in lats if l > y_clip)

    fig, ax = plt.subplots(figsize=(5.5, 3.5))
    ax.plot(steps_M, smoothed, color=C_SPARL, linewidth=2.0)

    ax.set_xlabel(r"Steps ($\times 10^6$)")
    ax.set_ylabel("Mean inference latency (ms)")
    ax.set_title("Training convergence — SPARL")
    ax.set_ylim(0, y_clip)
    ax.set_xlim(steps_M[0], steps_M[-1])
    _fmt_ms(ax)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    fig.tight_layout()
    _save(fig, out_dir, "learning_curve")


# ─────────────────────────────────────────────────────────────────────────────
# Plot 6 — Per-step latency evolution, one panel per size regime
# ─────────────────────────────────────────────────────────────────────────────

def _regime_step_curves(all_data: list, n_min: int, n_max: int) -> dict | None:
    """Collect per-step latencies from all topologies for n_min <= N <= n_max."""
    from collections import defaultdict
    step_rl  = defaultdict(list)
    step_dis = defaultdict(list)
    step_mod = defaultdict(list)
    step_ens = defaultdict(list)

    for data in all_data:
        for rec in data["networks"].values():
            n = rec.get("num_nodes", 0)
            if not (n_min <= n <= n_max):
                continue
            for seq in rec.get("sequences", []):
                for s in seq.get("steps", []):
                    t = s["step"]
                    step_rl[t].append(s["rl_lat_ms"])
                    if s.get("disnet_lat_ms") is not None:
                        step_dis[t].append(s["disnet_lat_ms"])
                    if s.get("modnn_lat_ms") is not None:
                        step_mod[t].append(s["modnn_lat_ms"])
                    if s.get("ensplit_lat_ms") is not None:
                        step_ens[t].append(s["ensplit_lat_ms"])

    if not step_rl:
        return None

    max_t = max(step_rl.keys()) + 1
    steps = list(range(max_t))

    def _stats(d):
        means = np.array([np.mean(d[t]) if d[t] else np.nan for t in steps])
        stds  = np.array([np.std(d[t])  if d[t] else np.nan for t in steps])
        n_rep = max((len(d[t]) for t in steps if d[t]), default=0)
        return means, stds, n_rep

    rl_mean,  rl_std,  n_reps = _stats(step_rl)
    dis_mean, dis_std, _      = _stats(step_dis)
    mod_mean, mod_std, _      = _stats(step_mod)
    ens_mean, ens_std, _      = _stats(step_ens)

    return {
        "steps":    steps,
        "n_reps":   n_reps,
        "rl_mean":  rl_mean,  "rl_std":  rl_std,
        "dis_mean": dis_mean, "dis_std": dis_std,
        "mod_mean": mod_mean, "mod_std": mod_std,
        "ens_mean": ens_mean, "ens_std": ens_std,
        "has_dis":  not np.all(np.isnan(dis_mean)),
        "has_mod":  not np.all(np.isnan(mod_mean)),
        "has_ens":  not np.all(np.isnan(ens_mean)),
    }


def _plot_step_regime_ax(ax, curves: dict, title: str) -> None:
    """Populate a single step-evolution axes: scale in seconds, CI as thin boundary lines."""
    steps  = curves["steps"]
    n_reps = curves["n_reps"]
    S = 1000.0  # ms → s

    def _draw(ax, mean, std, color, ls, lw, label):
        ax.plot(steps, mean / S, color=color, linewidth=lw, linestyle=ls, label=label)

    _draw(ax, curves["rl_mean"],  curves["rl_std"],  C_SPARL,   "-",  2.0, "SPARL")
    if curves["has_dis"]:
        _draw(ax, curves["dis_mean"], curves["dis_std"], C_DISNET,  "--", 1.8, "DiSNet")
    if curves["has_mod"]:
        _draw(ax, curves["mod_mean"], curves["mod_std"], C_MODNN,   ":",  1.8, "MoDNN")
    if curves.get("has_ens"):
        _draw(ax, curves["ens_mean"], curves["ens_std"], C_ENSPLIT, "-.", 1.8, "EnSplit")

    tick_step = max(1, len(steps) // 5)
    ax.set_xticks(steps[::tick_step])
    ax.set_xlabel("Time step")
    ax.set_ylabel("Mean inference latency (s)")
    ax.set_title(f"{title}\n({n_reps} repetitions)")
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{x:.1f}"))
    ax.legend(framealpha=0.9)
    ax.grid(axis="y", linestyle="--", alpha=0.4)


def plot_step_evolution_by_regime(topo_data: dict, out_dir: Path,
                                   stem_prefix: str = "") -> None:
    """One figure per size regime: per-step latency averaged across all topologies.
    CI shown as shaded band + thin boundary lines at mean ± 1 std."""
    all_data = list(topo_data.values())
    regimes  = [
        ("indist",   3,  10, r"In-distribution ($N\in\{3,\ldots,10\}$)"),
        ("ood_size", 11, 20, r"OOD size ($N\in\{11,\ldots,20\}$)"),
    ]

    for stem, n_min, n_max, title in regimes:
        curves = _regime_step_curves(all_data, n_min, n_max)
        if curves is None:
            print(f"  step_evolution_{stem}: no data, skipping")
            continue
        fig, ax = plt.subplots(figsize=(6, 4))
        _plot_step_regime_ax(ax, curves, title)
        fig.tight_layout()
        _save(fig, out_dir, f"{stem_prefix}step_evolution_{stem}")


# ─────────────────────────────────────────────────────────────────────────────
# Plot 7 — Single-sequence dynamics: link BW / mean load / frac HIGH / latency
# ─────────────────────────────────────────────────────────────────────────────

def plot_dynamics_paper(topo_data: dict, topo: str, net_name: str,
                        out_dir: Path, seq_idx: int = 0) -> None:
    """2×2 dynamics figure for one network, one raw sequence (no CI).
    Panels: mean link BW | mean node load | fraction HIGH | inference latency."""
    rec = topo_data[topo]["networks"].get(net_name)
    if rec is None:
        print(f"  dynamics: {net_name} not found in {topo}")
        return

    seqs = rec.get("sequences", [])
    if not seqs:
        return
    if seq_idx >= len(seqs):
        print(f"  dynamics: seq_idx={seq_idx} out of range ({len(seqs)} seqs)")
        return
    seq   = seqs[seq_idx]["steps"]
    T     = len(seq)
    steps = np.arange(T)

    def _arr(key):
        return np.array([s.get(key, np.nan) for s in seq], dtype=float)

    bw      = _arr("mean_eff_bw_mbit")
    load    = _arr("mean_load")
    frac_hi = _arr("frac_high")
    rl_l    = _arr("rl_lat_ms")      / 1000.0
    d_l     = _arr("disnet_lat_ms")  / 1000.0
    m_l     = _arr("modnn_lat_ms")   / 1000.0
    e_l     = _arr("ensplit_lat_ms") / 1000.0

    tick_step = max(1, T // 5)
    fig, axes = plt.subplots(2, 2, figsize=(10, 6), sharex=True)
    ax_bw, ax_ld  = axes[0, 0], axes[0, 1]
    ax_fh, ax_lat = axes[1, 0], axes[1, 1]

    # top-left: mean link BW
    ax_bw.plot(steps, bw, color="#E65100", linewidth=1.8)
    ax_bw.set_ylabel("Mean link BW (Mbit/s)")
    ax_bw.set_ylim(bottom=0)
    ax_bw.set_title("Link bandwidth (Gilbert–Elliott)")
    ax_bw.grid(axis="y", linestyle="--", alpha=0.4)

    # top-right: mean node load
    ax_ld.plot(steps, load, color="#6A1B9A", linewidth=1.8)
    ax_ld.set_ylabel(r"Mean node load $\bar{\rho}$")
    ax_ld.set_ylim(0, 1)
    ax_ld.set_title("Compute load (MMPP)")
    ax_ld.grid(axis="y", linestyle="--", alpha=0.4)

    # bottom-left: fraction HIGH
    ax_fh.plot(steps, frac_hi, color="#1565C0", linewidth=1.8,
               drawstyle="steps-post")
    ax_fh.set_ylabel("Fraction of nodes HIGH")
    ax_fh.set_xlabel("Time step")
    ax_fh.set_ylim(-0.05, 1.05)
    ax_fh.set_title("HIGH-load fraction")
    ax_fh.grid(axis="y", linestyle="--", alpha=0.4)

    # bottom-right: inference latency
    ax_lat.plot(steps, rl_l, color=C_SPARL,   linewidth=2.0, linestyle="-",  label="SPARL")
    if not np.all(np.isnan(d_l)):
        ax_lat.plot(steps, d_l, color=C_DISNET,  linewidth=1.8, linestyle="--", label="DiSNet")
    if not np.all(np.isnan(m_l)):
        ax_lat.plot(steps, m_l, color=C_MODNN,   linewidth=1.8, linestyle=":",  label="MoDNN")
    if not np.all(np.isnan(e_l)):
        ax_lat.plot(steps, e_l, color=C_ENSPLIT, linewidth=1.8, linestyle="-.", label="EnSplit")
    ax_lat.set_ylabel("Inference latency (s)")
    ax_lat.set_xlabel("Time step")
    ax_lat.set_ylim(bottom=0)
    ax_lat.set_title("Inference latency")
    ax_lat.legend(fontsize=9, framealpha=0.9)
    ax_lat.grid(axis="y", linestyle="--", alpha=0.4)

    for ax in axes.flatten():
        ax.set_xticks(steps[::tick_step])

    n_nodes = rec.get("num_nodes", "?")
    n_links = len(rec.get("edges", []))
    fig.suptitle(
        f"{TOPO_LABELS.get(topo, topo.upper())} network  "
        f"({n_nodes} nodes, {n_links} links)",
        fontsize=11)
    fig.tight_layout()
    _save(fig, out_dir, f"dynamics_{topo}_{net_name}_seq{seq_idx}")


# ─────────────────────────────────────────────────────────────────────────────
# Plot 8 — Hub frequency heatmap + adaptive vs frozen latency
# ─────────────────────────────────────────────────────────────────────────────

def plot_adaptation_paper(topo_data: dict, topo: str, net_name: str,
                          out_dir: Path) -> None:
    """2-panel adaptation figure: hub selection frequency heatmap (top)
    and adaptive vs frozen SPARL + baselines latency (bottom).
    Averaged across all sequences — no network name in title."""
    import matplotlib.colors as _mcolors

    rec = topo_data[topo]["networks"].get(net_name)
    if rec is None:
        print(f"  adaptation: {net_name} not found in {topo}")
        return

    seqs   = rec.get("sequences", [])
    n_seqs = len(seqs)
    if not seqs:
        return

    n_nodes = rec.get("num_nodes", 0)
    n_links = len(rec.get("edges", []))
    n_steps = max(len(seq["steps"]) for seq in seqs)
    steps   = np.arange(n_steps)
    tick_step = max(1, n_steps // 5)

    # hub frequency: fraction of sequences selecting node i at step t
    hub_freq = np.zeros((n_nodes, n_steps))
    for seq in seqs:
        for s in seq["steps"]:
            h = s.get("hub_node")
            if h is not None and 0 <= h < n_nodes:
                hub_freq[h, s["step"]] += 1.0
    hub_freq /= n_seqs

    def _build(key):
        return np.array(
            [[s.get(key, np.nan) for s in seq["steps"]] for seq in seqs],
            dtype=float)

    rl_l     = _build("rl_lat_ms")
    frozen_l = _build("frozen_lat_ms")
    d_l      = _build("disnet_lat_ms")
    m_l      = _build("modnn_lat_ms")

    def _band(ax, arr, color, ls, lw, label):
        with np.errstate(all="ignore"):
            mean = np.nanmean(arr, axis=0)
            std  = np.nanstd(arr, axis=0)
        valid = ~np.isnan(mean)
        if valid.any():
            s  = steps[valid]
            m  = mean[valid] / 1000.0
            sd = std[valid]  / 1000.0
            ax.plot(s, m, color=color, linewidth=lw, linestyle=ls, label=label)
            ax.fill_between(s, m - sd, m + sd, color=color, alpha=0.15)

    fig, axes = plt.subplots(2, 1, figsize=(8, 6), sharex=True)
    ax_hub, ax_lat = axes

    # top: hub heatmap
    _cmap = _mcolors.LinearSegmentedColormap.from_list(
        "hub_wr", ["white", "#C62828"])
    im = ax_hub.imshow(hub_freq, aspect="auto", origin="lower",
                       cmap=_cmap, vmin=0, vmax=1,
                       extent=[-0.5, n_steps - 0.5, -0.5, n_nodes - 0.5],
                       interpolation="nearest")
    fig.colorbar(im, ax=ax_hub, fraction=0.03, pad=0.02,
                 label="Hub selection frequency\n(fraction of sequences)")
    ax_hub.set_ylabel("Node ID")
    ax_hub.set_yticks(range(n_nodes))
    ax_hub.yaxis.set_tick_params(labelsize=8)
    ax_hub.set_title(
        f"Hub selection — {TOPO_LABELS.get(topo, topo.upper())} network  "
        f"({n_nodes} nodes, {n_links} links, {n_seqs} sequences)")
    ax_hub.grid(False)

    # bottom: adaptive vs frozen SPARL only (mean ± 1σ CI)
    _band(ax_lat, rl_l,     C_SPARL,  "-",  2.2, "SPARL (adaptive)")
    _band(ax_lat, frozen_l, "#D32F2F", "--", 1.8, "SPARL (frozen)")
    ax_lat.set_ylabel("Inference latency (s)")
    ax_lat.set_xlabel("Time step")
    ax_lat.set_xticks(steps[::tick_step])
    ax_lat.yaxis.set_major_formatter(
        mticker.FuncFormatter(lambda x, _: f"{x:.1f}"))
    ax_lat.legend(loc="upper left", fontsize=10, framealpha=0.95,
                  edgecolor="0.7", handlelength=2.5)
    ax_lat.grid(axis="y", linestyle="--", alpha=0.4)
    ax_lat.set_ylim(bottom=0)

    fig.tight_layout()
    _save(fig, out_dir, f"adaptation_{topo}_{net_name}")


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rgg", default="results/SPARL_K14_mod_rgg_dynamic.json")
    parser.add_argument("--ba",  default="results/SPARL_K14_mod_ba_dynamic.json")
    parser.add_argument("--ws",  default="results/SPARL_K14_mod_ws_dynamic.json")
    parser.add_argument("--er",  default="results/SPARL_K14_mod_er_dynamic.json")
    parser.add_argument("--out", default="plots/paper_K14")
    parser.add_argument("--lc",  default=None, help="Path to learning_curve.csv")
    parser.add_argument("--dyn-topo", default="rgg",
                        help="Topology for dynamics figure (rgg/ba/ws/er)")
    parser.add_argument("--dyn-net",  default="varnet_10nodes_test_0",
                        help="Network name for dynamics figure")
    args = parser.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("Loading JSON results …")
    topo_data = {t: load_json(getattr(args, t)) for t in ("rgg", "ba", "ws", "er")}
    tables    = {t: size_table(d) for t, d in topo_data.items()}
    agg       = aggregate_topologies(list(tables.values()))
    deg_recs  = [r for d in topo_data.values() for r in degree_data(d)]

    print("\nGenerating plots …")
    plot_aggregated(agg, out_dir)
    plot_per_topology(tables, out_dir)
    plot_speedup(agg, out_dir)
    plot_vs_degree(deg_recs, out_dir)
    plot_step_evolution_by_regime(topo_data, out_dir)
    # RGG-only versions for main paper
    plot_aggregated(tables["rgg"], out_dir,
                    stem="latency_vs_size_rgg",
                    title_note="RGG topology")
    plot_speedup(tables["rgg"], out_dir,
                 stem="speedup_vs_size_rgg",
                 title_note="RGG topology")
    plot_step_evolution_by_regime({"rgg": topo_data["rgg"]}, out_dir,
                                   stem_prefix="rgg_")
    # Generate dynamics candidates: first 5 RGG test networks, sequence 0
    dyn_candidates = [f"varnet_10nodes_test_{i}" for i in range(5)]
    for net in dyn_candidates:
        plot_dynamics_paper(topo_data, args.dyn_topo, net, out_dir, seq_idx=0)
    # Adaptation figure
    plot_adaptation_paper(topo_data, args.dyn_topo, args.dyn_net, out_dir)
    if args.lc:
        plot_learning_curve(args.lc, out_dir)

    print(f"\nDone. All plots in {out_dir}/")


if __name__ == "__main__":
    main()
