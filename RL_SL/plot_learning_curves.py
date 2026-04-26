"""plot_learning_curves.py – Seen vs. unseen learning-performance comparison.

Produces two figures that directly address the supervisor's request:

Figure 1 — Learning curve (seen training set over time)
  Mean latency on a sample of training graphs evaluated periodically during
  training, read from  checkpoints/.../learning_curve.csv.
  Shows how quickly the agent improves on known graphs.

Figure 2 — Seen vs. unseen bar chart (final performance)
  Compares mean latency and improvement % on in-distribution (BA, seen)
  vs. out-of-distribution (WS, RGG, ER, unseen) topologies using the
  JSON files produced by evaluate.py --save-json after training.
  This is the key generalization result figure.

Usage
-----
Single-model overview (one E run):
    python plot_learning_curves.py \\
        --curve checkpoints/variable_networks_gnn_E4/learning_curve.csv \\
        --results results/E4_ba.json results/E4_ws.json results/E4_rgg.json results/E4_er.json \\
        --labels "BA (seen)" "WS" "RGG" "ER" \\
        --run-name E4 \\
        --out-dir plots/learning_curves_E4

Multi-model comparison (compare E1–E4 generalization):
    python plot_learning_curves.py \\
        --multi-curves \\
            checkpoints/variable_networks_gnn_E1/learning_curve.csv \\
            checkpoints/variable_networks_gnn_E4/learning_curve.csv \\
        --multi-labels E1 E4 \\
        --results results/E4_ba.json results/E4_ws.json results/E4_rgg.json results/E4_er.json \\
        --labels "BA (seen)" "WS" "RGG" "ER" \\
        --out-dir plots/learning_curves_compare
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np


# ─────────────────────────────────────────────────────────────────────
# Smoothing
# ─────────────────────────────────────────────────────────────────────

def ema(values: list, alpha: float) -> list:
    """Exponential moving average.  alpha=1.0 → no smoothing."""
    if alpha >= 1.0:
        return list(values)
    out, s = [], None
    for v in values:
        s = v if s is None else alpha * v + (1 - alpha) * s
        out.append(s)
    return out


# ─────────────────────────────────────────────────────────────────────
# Data loading
# ─────────────────────────────────────────────────────────────────────

def load_curve(csv_path: Path) -> dict:
    """Load learning_curve.csv → {col_name: [values]} with 'step' as x-axis."""
    rows = []
    with open(csv_path, newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append({k: float(v) for k, v in row.items()})
    if not rows:
        return {}
    cols = list(rows[0].keys())
    return {c: [r[c] for r in rows] for c in cols}


def load_results(json_paths: list, labels: list) -> list:
    records = []
    for path, label in zip(json_paths, labels):
        with open(path) as f:
            records.append((label, json.load(f)))
    return records


# ─────────────────────────────────────────────────────────────────────
# Figure 1 — Learning curve (seen performance over time)
# ─────────────────────────────────────────────────────────────────────

def plot_learning_curve(curves: list, labels: list, out_dir: Path,
                        smooth_alpha: float = 1.0):
    """Plot seen latency over training steps for one or more runs.

    If smooth_alpha < 1.0 an EMA-smoothed line is drawn on top of the raw
    values (shown as a faint background), following standard RL paper practice.
    """
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not available – skipping.")
        return

    _COLORS = ["#1976D2", "#388E3C", "#F57C00", "#7B1FA2", "#D32F2F"]
    fig, ax = plt.subplots(figsize=(9, 5))

    for (curve, label), color in zip(zip(curves, labels), _COLORS):
        steps = curve.get("step", [])
        lat_key = "seen_lat_ms_all"
        if lat_key not in curve:
            lat_key = next((k for k in curve if k.startswith("seen_lat_ms_")), None)
        if lat_key is None or not steps:
            print(f"  WARNING: no latency data in curve for {label}, skipping.")
            continue
        lats_s = [v / 1000.0 for v in curve[lat_key]]
        steps_m = [s / 1e6 for s in steps]
        if smooth_alpha < 1.0:
            smoothed = ema(lats_s, smooth_alpha)
            ax.plot(steps_m, lats_s, "-", color=color, lw=1.0, alpha=0.25)
            ax.plot(steps_m, smoothed, "-", color=color, lw=2.2, label=label)
        else:
            ax.plot(steps_m, lats_s, "o-", color=color, lw=2, markersize=5, label=label)

    ax.set_xlabel("Training Steps (×10⁶)", fontsize=12)
    ax.set_ylabel("Mean Latency on Training Graphs (s)", fontsize=12)
    title = "Learning Curve — Training Graph Performance"
    if smooth_alpha < 1.0:
        title += f"  (EMA α={smooth_alpha})"
    ax.set_title(title, fontsize=12)
    ax.legend(fontsize=10)
    ax.grid(alpha=0.3, linestyle="--")
    ax.set_ylim(bottom=0)
    fig.tight_layout()

    out_dir.mkdir(parents=True, exist_ok=True)
    _save(fig, out_dir / "learning_curve_seen.pdf")
    _save(fig, out_dir / "learning_curve_seen.png")
    plt.close(fig)


def plot_per_topology_curves(curve: dict, out_dir: Path, run_name: str = "",
                             smooth_alpha: float = 1.0):
    """For mixed-topology runs: plot one curve per topology family."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return

    topo_keys = [k for k in curve if k.startswith("seen_lat_ms_") and k != "seen_lat_ms_all"]
    if not topo_keys or "step" not in curve:
        return

    _COLORS = {"ba": "#1976D2", "ws": "#388E3C", "rgg": "#F57C00", "er": "#7B1FA2"}
    fig, ax = plt.subplots(figsize=(9, 5))

    steps_m = [s / 1e6 for s in curve["step"]]
    for key in sorted(topo_keys):
        topo = key.replace("seen_lat_ms_", "")
        lats_s = [v / 1000.0 for v in curve[key]]
        color = _COLORS.get(topo, "#555555")
        if smooth_alpha < 1.0:
            ax.plot(steps_m, lats_s, "-", color=color, lw=1.0, alpha=0.25)
            ax.plot(steps_m, ema(lats_s, smooth_alpha), "-", color=color, lw=2.2,
                    label=f"{topo.upper()}")
        else:
            ax.plot(steps_m, lats_s, "o-", color=color, lw=2, markersize=5,
                    label=f"{topo.upper()}")

    ax.set_xlabel("Training Steps (×10⁶)", fontsize=12)
    ax.set_ylabel("Mean Latency on Training Graphs (s)", fontsize=12)
    title = "Per-Topology Learning Curve (Training Set)"
    if run_name:
        title += f" — {run_name}"
    if smooth_alpha < 1.0:
        title += f"  (EMA α={smooth_alpha})"
    ax.set_title(title, fontsize=12)
    ax.legend(fontsize=10)
    ax.grid(alpha=0.3, linestyle="--")
    ax.set_ylim(bottom=0)
    fig.tight_layout()

    out_dir.mkdir(parents=True, exist_ok=True)
    _save(fig, out_dir / "learning_curve_per_topology.pdf")
    _save(fig, out_dir / "learning_curve_per_topology.png")
    plt.close(fig)


# ─────────────────────────────────────────────────────────────────────
# Figure 2 — Per-topology final performance
# ─────────────────────────────────────────────────────────────────────

def plot_seen_vs_unseen_final(records: list, out_dir: Path, run_name: str = ""):
    """Bar chart: per-topology final performance (all topologies are seen during training)."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.patches import Patch
    except ImportError:
        return

    labels     = [r[0] for r in records]
    summaries  = [r[1] for r in records]
    mean_rl    = [s.get("mean_rl_lat_s")            for s in summaries]
    mean_d     = [s.get("mean_disnet_lat_s")         for s in summaries]
    mean_m     = [s.get("mean_modnn_lat_s")          for s in summaries]
    impr_d     = [s.get("mean_impr_vs_disnet_pct")   for s in summaries]
    impr_m     = [s.get("mean_impr_vs_modnn_pct")    for s in summaries]

    x = np.arange(len(labels))
    w = 0.25

    out_dir.mkdir(parents=True, exist_ok=True)

    # ── Latency bar chart ──
    fig, ax = plt.subplots(figsize=(max(8, 2.5 * len(labels)), 5))
    ax.bar(x - w, mean_rl, w, label="SPARL", color="#2196F3", edgecolor="k", lw=0.7)
    ax.bar(x,     mean_d,  w, label="DiSNet",   color="#4CAF50", edgecolor="k", lw=0.7)
    ax.bar(x + w, mean_m,  w, label="MODNN",    color="#FF9800", edgecolor="k", lw=0.7)
    ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=11)
    ax.set_ylabel("Mean Inference Latency (s)", fontsize=12)
    title = "Final Performance by Topology: Latency"
    if run_name:
        title += f" — {run_name}"
    ax.set_title(title, fontsize=12)
    ax.legend(fontsize=10)
    ax.grid(axis="y", alpha=0.3, linestyle="--")
    ax.set_ylim(bottom=0)
    fig.tight_layout()
    _save(fig, out_dir / "seen_vs_unseen_final_latency.pdf")
    _save(fig, out_dir / "seen_vs_unseen_final_latency.png")
    plt.close(fig)

    # ── Improvement % ──
    fig, ax = plt.subplots(figsize=(max(8, 2.5 * len(labels)), 5))
    ax.bar(x - w / 2, impr_d, w, label="vs DiSNet", color="#1976D2", edgecolor="k", lw=0.7)
    ax.bar(x + w / 2, impr_m, w, label="vs MODNN",  color="#E65100", edgecolor="k", lw=0.7)
    ax.axhline(0, color="black", lw=0.9)
    ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=11)
    ax.set_ylabel("Mean Latency Improvement (%)", fontsize=12)
    title = "Final Performance by Topology: Improvement over Baselines"
    if run_name:
        title += f" — {run_name}"
    ax.set_title(title, fontsize=12)
    ax.legend(fontsize=10)
    ax.grid(axis="y", alpha=0.3, linestyle="--")
    fig.tight_layout()
    _save(fig, out_dir / "seen_vs_unseen_final_improvement.pdf")
    _save(fig, out_dir / "seen_vs_unseen_final_improvement.png")
    plt.close(fig)


# ─────────────────────────────────────────────────────────────────────
# Combined figure: learning curve + final bar side by side
# ─────────────────────────────────────────────────────────────────────

def plot_combined(curve: dict, records: list, out_dir: Path, run_name: str = ""):
    """Two-panel figure: left=learning curve, right=seen/unseen improvement."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return

    fig, (ax_left, ax_right) = plt.subplots(1, 2, figsize=(14, 5))

    # Left: learning curve
    steps_m = [s / 1e6 for s in curve.get("step", [])]
    lat_key = "seen_lat_ms_all"
    if lat_key not in curve:
        lat_key = next((k for k in curve if k.startswith("seen_lat_ms_")), None)
    if lat_key and steps_m:
        lats_s = [v / 1000.0 for v in curve[lat_key]]
        ax_left.plot(steps_m, lats_s, "o-", color="#1976D2", lw=2, markersize=5,
                     label="Seen (training graphs)")
        ax_left.set_xlabel("Training Steps (×10⁶)", fontsize=11)
        ax_left.set_ylabel("Mean Latency (s)", fontsize=11)
        ax_left.set_title("Learning Curve — Training Set", fontsize=11)
        ax_left.legend(fontsize=9)
        ax_left.grid(alpha=0.3, linestyle="--")
        ax_left.set_ylim(bottom=0)
    else:
        ax_left.text(0.5, 0.5, "No learning curve data", ha="center", va="center",
                     transform=ax_left.transAxes, fontsize=11, color="grey")
        ax_left.axis("off")

    # Right: per-topology improvement
    labels  = [r[0] for r in records]
    impr_d  = [r[1].get("mean_impr_vs_disnet_pct") for r in records]
    impr_m  = [r[1].get("mean_impr_vs_modnn_pct")  for r in records]
    x = np.arange(len(labels))
    w = 0.3
    ax_right.bar(x - w / 2, impr_d, w, label="vs DiSNet", color="#1976D2", edgecolor="k", lw=0.7)
    ax_right.bar(x + w / 2, impr_m, w, label="vs MODNN",  color="#E65100", edgecolor="k", lw=0.7)
    ax_right.axhline(0, color="black", lw=0.9)
    ax_right.set_xticks(x); ax_right.set_xticklabels(labels, fontsize=10)
    ax_right.set_ylabel("Mean Improvement (%)", fontsize=11)
    ax_right.set_title("Final Performance by Topology", fontsize=11)
    ax_right.legend(fontsize=9)
    ax_right.grid(axis="y", alpha=0.3, linestyle="--")

    if run_name:
        fig.suptitle(f"Training & Generalization — {run_name}", fontsize=13, fontweight="bold")
    fig.tight_layout()
    out_dir.mkdir(parents=True, exist_ok=True)
    _save(fig, out_dir / "training_and_generalization.pdf")
    _save(fig, out_dir / "training_and_generalization.png")
    plt.close(fig)


# ─────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────

def _save(fig, path: Path):
    fig.savefig(path, dpi=180, bbox_inches="tight")
    print(f"  Saved → {path}")


def print_table(records: list, run_name: str = ""):
    title = "Final Generalization"
    if run_name:
        title += f"  [{run_name}]"
    print("\n" + "=" * 72)
    print(f"  {title}")
    print("=" * 72)
    print(f"  {'Condition':<22} {'RL (s)':>8} {'DiSNet (s)':>11} "
          f"{'MODNN (s)':>10} {'vs DiSNet':>10} {'vs MODNN':>9}")
    print("-" * 72)
    for label, s in records:
        def f(v, fmt=".2f"):
            return f"{v:{fmt}}" if v is not None else "  N/A"
        print(f"  {label:<22} {f(s.get('mean_rl_lat_s')):>8} "
              f"{f(s.get('mean_disnet_lat_s')):>11} "
              f"{f(s.get('mean_modnn_lat_s')):>10} "
              f"{f(s.get('mean_impr_vs_disnet_pct'), '+.1f'):>9}% "
              f"{f(s.get('mean_impr_vs_modnn_pct'), '+.1f'):>8}%")
    print("=" * 72 + "\n")


# ─────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Plot learning curves and seen-vs-unseen comparison"
    )
    parser.add_argument("--curve", type=str, default=None,
                        help="Path to a single learning_curve.csv file.")
    parser.add_argument("--multi-curves", nargs="+", type=str, default=None,
                        help="Multiple learning_curve.csv files for comparison.")
    parser.add_argument("--multi-labels", nargs="+", type=str, default=None,
                        help="Labels for --multi-curves (same order).")
    parser.add_argument("--results", nargs="+", type=str, default=None,
                        help="JSON result files from evaluate.py --save-json. "
                             "Order: BA WS RGG ER (or whatever topologies you evaluated).")
    parser.add_argument("--labels", nargs="+", type=str, default=None,
                        help="Display labels for --results (same order). "
                             "First is treated as 'seen', rest as 'unseen'.")
    parser.add_argument("--run-name", type=str, default="",
                        help="Run label shown in figure titles (e.g. E4).")
    parser.add_argument("--smooth", type=float, default=1.0, metavar="ALPHA",
                        help="EMA smoothing factor (0 < alpha ≤ 1.0). "
                             "alpha=0.3 is heavy, alpha=0.6 is light, alpha=1.0 = no smoothing. "
                             "Raw values are shown as a faint background when smoothing is active.")
    parser.add_argument("--out-dir", type=str, default="plots/learning_curves",
                        help="Output directory for figures.")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)

    # ── Load learning curves ──
    curves, curve_labels = [], []
    if args.curve:
        curves.append(load_curve(Path(args.curve)))
        curve_labels.append(args.run_name or Path(args.curve).parent.name)
    elif args.multi_curves:
        for p, lbl in zip(args.multi_curves,
                          args.multi_labels or [Path(p).parent.name for p in args.multi_curves]):
            curves.append(load_curve(Path(p)))
            curve_labels.append(lbl)

    # ── Load eval results ──
    records = []
    if args.results:
        auto_labels = args.labels or ["BA", "WS", "RGG", "ER"][:len(args.results)]
        labels = auto_labels
        records = load_results([Path(p) for p in args.results], labels)

    # ── Plot ──
    if curves and len(curves) == 1:
        plot_learning_curve(curves, curve_labels, out_dir, smooth_alpha=args.smooth)
        plot_per_topology_curves(curves[0], out_dir, run_name=args.run_name,
                                 smooth_alpha=args.smooth)
    elif curves:
        plot_learning_curve(curves, curve_labels, out_dir, smooth_alpha=args.smooth)

    if records:
        print_table(records, run_name=args.run_name)
        plot_seen_vs_unseen_final(records, out_dir, run_name=args.run_name)

    if curves and len(curves) == 1 and records:
        plot_combined(curves[0], records, out_dir, run_name=args.run_name)
