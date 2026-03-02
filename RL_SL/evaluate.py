"""
evaluate.py – Evaluate a trained PPO policy on the split-inference task.

Reports:
  • Mean / std / min / max latency over test episodes
  • Improvement vs. a random baseline
  • Per-episode action breakdowns (optional verbose mode)

Run::

    python evaluate.py                        # defaults
    python evaluate.py --episodes 200 --verbose
"""

import argparse
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch

from config import (
    BEST_MODEL_PATH,
    CHECKPOINT_DIR,
    DEVICE,
    DISNET_BW_CAP,
    DISNET_GRAPH_PATH,
    DISNET_GRAPH_PATHS,
    EVAL_EPISODES,
    LOG_DIR,
    SEED,
)
from action_space import DEFAULT_SPEC, sample_random_action
from environment import SplitEnv
from model import ActorCritic
from state_encoder import state_dim
from utils import set_seed, setup_logging

logger = setup_logging("evaluate")


# ─────────────────────────────────────────────────
# Evaluation helpers
# ─────────────────────────────────────────────────

def evaluate_policy(
    ac: ActorCritic,
    env: SplitEnv,
    episodes: int = EVAL_EPISODES,
    deterministic: bool = True,
    device: str = DEVICE,
) -> Dict[str, float]:
    """
    Run the trained policy and collect latency statistics.

    Parameters
    ----------
    ac : ActorCritic
        Trained model (eval mode).
    env : SplitEnv
    episodes : int
    deterministic : bool
        Use the mean action (True) or sample (False).
    device : str

    Returns
    -------
    dict with ``mean_latency``, ``std_latency``, ``min_latency``,
    ``max_latency``, ``mean_reward``, and per-episode details.
    """
    ac.eval()
    latencies = []
    rewards = []
    distinct_nodes_list = []
    hub_nodes_list = []
    details: List[Dict] = []

    for ep in range(episodes):
        obs, _ = env.reset()
        obs_t = torch.as_tensor(obs, dtype=torch.float32, device=device)
        action, _, _ = ac.act(obs_t, deterministic=deterministic)
        _, reward, _, _, info = env.step(action.cpu().numpy())

        latencies.append(info["latency_ms"])
        rewards.append(reward)
        distinct_nodes_list.append(info.get("num_distinct_nodes", 0))
        hub_nodes_list.append(info.get("hub_node", -1))
        details.append(info)

    # Most-common hub across episodes
    hub_mode = int(max(set(hub_nodes_list), key=hub_nodes_list.count)) if hub_nodes_list else -1

    return {
        "mean_latency": float(np.mean(latencies)),
        "std_latency": float(np.std(latencies)),
        "min_latency": float(np.min(latencies)),
        "max_latency": float(np.max(latencies)),
        "mean_reward": float(np.mean(rewards)),
        "mean_distinct_nodes": float(np.mean(distinct_nodes_list)),
        "hub_mode": hub_mode,
        "details": details,
    }


def evaluate_random_baseline(
    env: SplitEnv,
    episodes: int = EVAL_EPISODES,
) -> Dict[str, float]:
    """
    Evaluate a uniformly-random policy for comparison.
    """
    latencies = []
    rewards = []

    for _ in range(episodes):
        obs, _ = env.reset()
        action = sample_random_action(env.spec_action)
        _, reward, _, _, info = env.step(action)
        latencies.append(info["latency_ms"])
        rewards.append(reward)

    return {
        "mean_latency": float(np.mean(latencies)),
        "std_latency": float(np.std(latencies)),
        "min_latency": float(np.min(latencies)),
        "max_latency": float(np.max(latencies)),
        "mean_reward": float(np.mean(rewards)),
    }


# ─────────────────────────────────────────────────
# Plotting
# ─────────────────────────────────────────────────

PLOT_DIR = Path(__file__).resolve().parent / "plots"


def plot_comparison(all_results: Dict[int, Dict], save_dir: Optional[Path] = None):
    """
    Generate comparison plots (line + bar) and save as PNG/PDF.

    Produces two sets of plots, each with line and bar variants:

    **Set A – RL Agent vs DiSNet (focused):**
      A1.  Line plot  (RL vs DiSNet-Live latency)
      A1b. Bar chart  (RL vs DiSNet-Live latency)
      A2.  Bar chart  (Improvement-% over DiSNet-Live)

    **Set B – RL Agent vs DiSNet vs MODNN (full comparison):**
      B1.  Bar chart  (RL vs DiSNet-Live vs MODNN-Live latency)
      B1b. Line plot  (RL vs DiSNet-Live vs MODNN-Live latency)
      B2.  Bar chart  (Speedup factor vs both baselines)

    Only called when the agent beats DiSNet on at least one network.
    """
    try:
        import matplotlib
        matplotlib.use("Agg")  # headless (SLURM)
        import matplotlib.pyplot as plt
    except ImportError:
        logger.warning("matplotlib not available – skipping plots.")
        return

    if save_dir is None:
        save_dir = PLOT_DIR
    save_dir.mkdir(parents=True, exist_ok=True)

    net_ids = sorted(all_results.keys())
    n = len(net_ids)
    if n == 0:
        return

    # ── Extract data (live measurements only for plots) ──
    rl_lats = [all_results[i]["rl_latency_s"] for i in net_ids]
    disnet_live = [all_results[i]["disnet_latency_live_s"] for i in net_ids]
    modnn_live = [all_results[i].get("modnn_latency_live_s", float("inf")) for i in net_ids]

    # Replace inf with 0 for plotting
    disnet_live = [v if v < 1e6 else 0 for v in disnet_live]
    modnn_live = [v if v < 1e6 else 0 for v in modnn_live]

    x = np.arange(n)

    # ════════════════════════════════════════════════════════
    # SET A: RL Agent vs DiSNet (focused, line plot)
    # ════════════════════════════════════════════════════════

    # ────────────────────────────────────────────
    # A1: RL Agent vs DiSNet-Live – Latency line plot
    # ────────────────────────────────────────────
    fig_a1, ax_a1 = plt.subplots(figsize=(9, 6))

    ax_a1.plot(x, rl_lats, marker="o", markersize=9, linewidth=2.5,
               color="#2196F3", label="RL Agent (Ours)", zorder=3)
    ax_a1.plot(x, disnet_live, marker="s", markersize=9, linewidth=2.5,
               color="#4CAF50", label="DiSNet (Live GPU)", zorder=3)

    # Value labels at each point
    for xi, rl_v, dl_v in zip(x, rl_lats, disnet_live):
        ax_a1.annotate(f"{rl_v:.3f}s", (xi, rl_v), textcoords="offset points",
                       xytext=(0, 10), ha="center", fontsize=9, fontweight="bold",
                       color="#1565C0")
        ax_a1.annotate(f"{dl_v:.3f}s", (xi, dl_v), textcoords="offset points",
                       xytext=(0, -15), ha="center", fontsize=9, fontweight="bold",
                       color="#2E7D32")

    ax_a1.set_xlabel("Network", fontsize=13, fontweight="bold")
    ax_a1.set_ylabel("Inference Latency (seconds)", fontsize=13, fontweight="bold")
    ax_a1.set_title("RL Agent vs DiSNet – Inference Latency (Live GPU)",
                    fontsize=15, fontweight="bold")
    ax_a1.set_xticks(x)
    ax_a1.set_xticklabels([f"Network {i}" for i in net_ids], fontsize=11)
    ax_a1.legend(fontsize=11, loc="upper left")
    ax_a1.grid(alpha=0.3, linestyle="--")
    ax_a1.set_ylim(bottom=0)

    fig_a1.tight_layout()
    fig_a1.savefig(save_dir / "rl_vs_disnet_latency.png", dpi=200, bbox_inches="tight")
    fig_a1.savefig(save_dir / "rl_vs_disnet_latency.pdf", bbox_inches="tight")
    plt.close(fig_a1)
    logger.info("  Saved RL-vs-DiSNet latency line plot → %s",
                save_dir / "rl_vs_disnet_latency.png")

    # ────────────────────────────────────────────
    # A1b: RL Agent vs DiSNet-Live – Latency bar chart
    # ────────────────────────────────────────────
    fig_a1b, ax_a1b = plt.subplots(figsize=(9, 6))
    w2 = 0.30

    bars_rl_a = ax_a1b.bar(x - w2 / 2, rl_lats, w2, label="RL Agent (Ours)",
                           color="#2196F3", edgecolor="black", linewidth=0.8, zorder=3)
    bars_dl_a = ax_a1b.bar(x + w2 / 2, disnet_live, w2, label="DiSNet (Live GPU)",
                           color="#4CAF50", edgecolor="black", linewidth=0.8, zorder=3)

    for bars in [bars_rl_a, bars_dl_a]:
        for bar in bars:
            h = bar.get_height()
            if h > 0:
                ax_a1b.text(bar.get_x() + bar.get_width() / 2., h + 0.01,
                            f"{h:.3f}s", ha="center", va="bottom", fontsize=9,
                            fontweight="bold")

    ax_a1b.set_xlabel("Network", fontsize=13, fontweight="bold")
    ax_a1b.set_ylabel("Inference Latency (seconds)", fontsize=13, fontweight="bold")
    ax_a1b.set_title("RL Agent vs DiSNet – Inference Latency (Live GPU)",
                     fontsize=15, fontweight="bold")
    ax_a1b.set_xticks(x)
    ax_a1b.set_xticklabels([f"Network {i}" for i in net_ids], fontsize=11)
    ax_a1b.legend(fontsize=11, loc="upper left")
    ax_a1b.grid(axis="y", alpha=0.3, linestyle="--")
    ax_a1b.set_ylim(bottom=0)

    fig_a1b.tight_layout()
    fig_a1b.savefig(save_dir / "rl_vs_disnet_latency_bar.png", dpi=200, bbox_inches="tight")
    fig_a1b.savefig(save_dir / "rl_vs_disnet_latency_bar.pdf", bbox_inches="tight")
    plt.close(fig_a1b)
    logger.info("  Saved RL-vs-DiSNet latency bar chart → %s",
                save_dir / "rl_vs_disnet_latency_bar.png")

    # ────────────────────────────────────────────
    # A2: Improvement % over DiSNet-Live
    # ────────────────────────────────────────────
    improvements = []
    for i in net_ids:
        dl = all_results[i]["disnet_latency_live_s"]
        if dl < 1e6 and dl > 0:
            imp = (dl - all_results[i]["rl_latency_s"]) / dl * 100.0
        else:
            imp = 0.0
        improvements.append(imp)

    fig_a2, ax_a2 = plt.subplots(figsize=(8, 5))
    colors = ["#2196F3" if imp >= 0 else "#F44336" for imp in improvements]
    bars_imp = ax_a2.bar(x, improvements, 0.5, color=colors, edgecolor="black",
                         linewidth=0.8, zorder=3)

    for bar, imp in zip(bars_imp, improvements):
        h = bar.get_height()
        va = "bottom" if h >= 0 else "top"
        ax_a2.text(bar.get_x() + bar.get_width() / 2., h + (0.5 if h >= 0 else -0.5),
                   f"{imp:+.1f}%", ha="center", va=va, fontsize=11, fontweight="bold")

    ax_a2.axhline(y=0, color="black", linewidth=0.8)
    ax_a2.set_xlabel("Network", fontsize=13, fontweight="bold")
    ax_a2.set_ylabel("Improvement over DiSNet-Live (%)", fontsize=13, fontweight="bold")
    ax_a2.set_title("RL Agent Improvement over DiSNet (per Network)",
                    fontsize=14, fontweight="bold")
    ax_a2.set_xticks(x)
    ax_a2.set_xticklabels([f"Network {i}" for i in net_ids], fontsize=11)
    ax_a2.grid(axis="y", alpha=0.3, linestyle="--")

    fig_a2.tight_layout()
    fig_a2.savefig(save_dir / "rl_vs_disnet_improvement.png", dpi=200, bbox_inches="tight")
    fig_a2.savefig(save_dir / "rl_vs_disnet_improvement.pdf", bbox_inches="tight")
    plt.close(fig_a2)
    logger.info("  Saved RL-vs-DiSNet improvement plot → %s",
                save_dir / "rl_vs_disnet_improvement.png")

    # ════════════════════════════════════════════════════════
    # SET B: RL Agent vs DiSNet vs MODNN (full comparison)
    # ════════════════════════════════════════════════════════

    # ────────────────────────────────────────────
    # B1: Grouped bar chart – RL vs DiSNet-Live vs MODNN-Live
    # ────────────────────────────────────────────
    fig_b1, ax_b1 = plt.subplots(figsize=(10, 6))
    w3 = 0.25

    bars_rl_b = ax_b1.bar(x - w3, rl_lats, w3, label="RL Agent (Ours)",
                          color="#2196F3", edgecolor="black", linewidth=0.8, zorder=3)
    bars_dl_b = ax_b1.bar(x, disnet_live, w3, label="DiSNet (Live GPU)",
                          color="#4CAF50", edgecolor="black", linewidth=0.8, zorder=3)
    bars_ml_b = ax_b1.bar(x + w3, modnn_live, w3, label="MODNN (Live GPU)",
                          color="#FF9800", edgecolor="black", linewidth=0.8, zorder=3)

    for bars in [bars_rl_b, bars_dl_b, bars_ml_b]:
        for bar in bars:
            h = bar.get_height()
            if h > 0:
                ax_b1.text(bar.get_x() + bar.get_width() / 2., h + 0.02,
                           f"{h:.3f}s", ha="center", va="bottom", fontsize=8,
                           fontweight="bold")

    ax_b1.set_xlabel("Network", fontsize=13, fontweight="bold")
    ax_b1.set_ylabel("Inference Latency (seconds)", fontsize=13, fontweight="bold")
    ax_b1.set_title("RL Agent vs DiSNet vs MODNN – Inference Latency (Live GPU)",
                    fontsize=15, fontweight="bold")
    ax_b1.set_xticks(x)
    ax_b1.set_xticklabels([f"Network {i}" for i in net_ids], fontsize=11)
    ax_b1.legend(fontsize=10, loc="upper left")
    ax_b1.grid(axis="y", alpha=0.3, linestyle="--")
    ax_b1.set_ylim(bottom=0)

    fig_b1.tight_layout()
    fig_b1.savefig(save_dir / "latency_comparison_all.png", dpi=200, bbox_inches="tight")
    fig_b1.savefig(save_dir / "latency_comparison_all.pdf", bbox_inches="tight")
    plt.close(fig_b1)
    logger.info("  Saved full latency comparison bar chart → %s",
                save_dir / "latency_comparison_all.png")

    # ────────────────────────────────────────────
    # B1b: Line plot – RL vs DiSNet-Live vs MODNN-Live
    # ────────────────────────────────────────────
    fig_b1b, ax_b1b = plt.subplots(figsize=(10, 6))

    ax_b1b.plot(x, rl_lats, marker="o", markersize=9, linewidth=2.5,
                color="#2196F3", label="RL Agent (Ours)", zorder=3)
    ax_b1b.plot(x, disnet_live, marker="s", markersize=9, linewidth=2.5,
                color="#4CAF50", label="DiSNet (Live GPU)", zorder=3)
    ax_b1b.plot(x, modnn_live, marker="D", markersize=9, linewidth=2.5,
                color="#FF9800", label="MODNN (Live GPU)", zorder=3)

    for xi, rl_v, dl_v, ml_v in zip(x, rl_lats, disnet_live, modnn_live):
        ax_b1b.annotate(f"{rl_v:.3f}s", (xi, rl_v), textcoords="offset points",
                        xytext=(0, 10), ha="center", fontsize=8, fontweight="bold",
                        color="#1565C0")
        ax_b1b.annotate(f"{dl_v:.3f}s", (xi, dl_v), textcoords="offset points",
                        xytext=(0, -15), ha="center", fontsize=8, fontweight="bold",
                        color="#2E7D32")
        if ml_v > 0:
            ax_b1b.annotate(f"{ml_v:.3f}s", (xi, ml_v), textcoords="offset points",
                            xytext=(0, 10), ha="center", fontsize=8, fontweight="bold",
                            color="#E65100")

    ax_b1b.set_xlabel("Network", fontsize=13, fontweight="bold")
    ax_b1b.set_ylabel("Inference Latency (seconds)", fontsize=13, fontweight="bold")
    ax_b1b.set_title("RL Agent vs DiSNet vs MODNN – Inference Latency (Live GPU)",
                     fontsize=15, fontweight="bold")
    ax_b1b.set_xticks(x)
    ax_b1b.set_xticklabels([f"Network {i}" for i in net_ids], fontsize=11)
    ax_b1b.legend(fontsize=10, loc="upper left")
    ax_b1b.grid(alpha=0.3, linestyle="--")
    ax_b1b.set_ylim(bottom=0)

    fig_b1b.tight_layout()
    fig_b1b.savefig(save_dir / "latency_comparison_all_line.png", dpi=200, bbox_inches="tight")
    fig_b1b.savefig(save_dir / "latency_comparison_all_line.pdf", bbox_inches="tight")
    plt.close(fig_b1b)
    logger.info("  Saved full latency comparison line plot → %s",
                save_dir / "latency_comparison_all_line.png")

    # ────────────────────────────────────────────
    # B2: Speedup factor (RL vs each baseline)
    # ────────────────────────────────────────────
    fig_b2, ax_b2 = plt.subplots(figsize=(10, 5))

    speedup_disnet = [d / r if r > 0 else 0 for d, r in zip(disnet_live, rl_lats)]
    speedup_modnn = [m / r if r > 0 else 0 for m, r in zip(modnn_live, rl_lats)]

    bars_sd = ax_b2.bar(x - 0.2, speedup_disnet, 0.35, label="vs DiSNet (Live GPU)",
                      color="#2196F3", edgecolor="black", linewidth=0.8, zorder=3)
    bars_sm = ax_b2.bar(x + 0.2, speedup_modnn, 0.35, label="vs MODNN (Live GPU)",
                      color="#FF9800", edgecolor="black", linewidth=0.8, zorder=3)

    for bars in [bars_sd, bars_sm]:
        for bar in bars:
            h = bar.get_height()
            if h > 0:
                ax_b2.text(bar.get_x() + bar.get_width() / 2., h + 0.02,
                         f"{h:.2f}×", ha="center", va="bottom", fontsize=10,
                         fontweight="bold")

    ax_b2.axhline(y=1.0, color="red", linewidth=1.0, linestyle="--", alpha=0.7,
                label="Break-even (1.0×)")
    ax_b2.set_xlabel("Network", fontsize=13, fontweight="bold")
    ax_b2.set_ylabel("Speedup Factor", fontsize=13, fontweight="bold")
    ax_b2.set_title("RL Agent Speedup over Baselines", fontsize=14, fontweight="bold")
    ax_b2.set_xticks(x)
    ax_b2.set_xticklabels([f"Network {i}" for i in net_ids], fontsize=11)
    ax_b2.legend(fontsize=10)
    ax_b2.grid(axis="y", alpha=0.3, linestyle="--")
    ax_b2.set_ylim(bottom=0)

    fig_b2.tight_layout()
    fig_b2.savefig(save_dir / "speedup_factor.png", dpi=200, bbox_inches="tight")
    fig_b2.savefig(save_dir / "speedup_factor.pdf", bbox_inches="tight")
    plt.close(fig_b2)
    logger.info("  Saved speedup plot → %s", save_dir / "speedup_factor.png")


# ─────────────────────────────────────────────────
# Multi-network evaluation
# ─────────────────────────────────────────────────

def main_all_networks(
    model_path: str = str(BEST_MODEL_PATH),
    episodes: int = EVAL_EPISODES,
    seed: int = SEED,
    device: str = DEVICE,
    verbose: bool = False,
    use_offline: bool = False,
    live_disnet: bool = True,
    disnet_runs: int = 3,
):
    """
    Evaluate the trained model on each of the 4 DiSNet networks separately
    and compare latency to:
      1. **Live DiSNet** – runs DiSNet's actual ``opt_DiSNet()`` on the
         same GPU so compute times are directly comparable.
      2. CSV baselines – historical DiSNet / MODNN latencies from logs.
    """
    from profiling import generate_profiles_from_disnet_graph
    from baseline_disnet import get_baseline_latencies

    # Auto-detect checkpoint
    all_net_ckpt = CHECKPOINT_DIR / "all_networks" / "ppo_best.pt"
    if model_path == str(BEST_MODEL_PATH) and all_net_ckpt.exists():
        model_path = str(all_net_ckpt)
        logger.info("Auto-selected all-networks checkpoint: %s", model_path)

    baselines = get_baseline_latencies()

    # ── Live DiSNet baselines (same GPU, same model) ──
    live_baselines: Dict[int, float] = {}
    if live_disnet:
        try:
            from run_disnet_live import run_all_networks as _run_live
            logger.info("Running live DiSNet inference (%d runs) …", disnet_runs)
            live_results = _run_live(
                max_bandwidth=DISNET_BW_CAP,
                num_runs=disnet_runs,
                device=device,
            )
            for net_id, res in live_results.items():
                live_baselines[net_id] = res["latency_s"]
                logger.info(
                    "  Live DiSNet network %d: %.4f s  (path=%s, devs=%s)",
                    net_id, res["latency_s"], res["path"],
                    res["num_devices_per_group"],
                )
        except Exception as exc:
            logger.warning("Live DiSNet run failed: %s", exc)
            import traceback
            traceback.print_exc()

    # ── Live MODNN baselines (same GPU, same model) ──
    live_modnn_baselines: Dict[int, float] = {}
    if live_disnet:  # run MODNN live whenever we run DiSNet live
        try:
            from run_modnn_live import run_all_networks as _run_modnn_live
            logger.info("Running live MODNN inference (%d runs) …", disnet_runs)
            modnn_live_results = _run_modnn_live(
                max_bandwidth=DISNET_BW_CAP,
                num_runs=disnet_runs,
                device=device,
            )
            for net_id, res in modnn_live_results.items():
                live_modnn_baselines[net_id] = res["latency_s"]
                logger.info(
                    "  Live MODNN network %d: %.4f s  (devs=%s, nodes=%s)",
                    net_id, res["latency_s"], res["num_devices"],
                    res["device_nodes"],
                )
        except Exception as exc:
            logger.warning("Live MODNN run failed: %s", exc)
            import traceback
            traceback.print_exc()

    print("=" * 80)
    print("  RL Agent vs DiSNet & MODNN  –  Per-Network Evaluation")
    if live_baselines:
        print("  (DiSNet-Live = actual GPU inference on this machine)")
    print("=" * 80)

    all_results = {}

    for net_id, net_path in enumerate(DISNET_GRAPH_PATHS):
        if not net_path.exists():
            logger.warning("Network %d not found: %s", net_id, net_path)
            continue

        node_profiles, link_profiles = generate_profiles_from_disnet_graph(
            str(net_path),
            max_bandwidth_cap=DISNET_BW_CAP,
        )
        num_nodes = len(node_profiles)
        env = SplitEnv(
            num_nodes=num_nodes,
            max_chunks=num_nodes,
            use_offline_profiles=use_offline,
            seed=seed,
            inject_node_profiles=node_profiles,
            inject_link_profiles=link_profiles,
            network_id=net_id,
        )

        obs_d = state_dim(env.num_nodes, env.max_groups)
        ac = ActorCritic(obs_d, env.spec_action)
        ckpt = Path(model_path)
        if ckpt.exists():
            ac.load_state_dict(torch.load(ckpt, map_location=device, weights_only=True))
        else:
            logger.warning("Checkpoint %s not found, using untrained model.", ckpt)
        ac = ac.to(device)

        # Evaluate RL agent
        stats = evaluate_policy(ac, env, episodes=episodes, device=device)

        # RL latency in seconds (estimate_latency returns ms)
        rl_latency_s = stats["mean_latency"] / 1000.0

        # Baselines
        disnet_lat_csv  = baselines.get(net_id, {}).get("DiSNet", float("inf"))
        modnn_lat_csv   = baselines.get(net_id, {}).get("MODNN", float("inf"))
        disnet_lat_live = live_baselines.get(net_id, float("inf"))
        modnn_lat_live  = live_modnn_baselines.get(net_id, float("inf"))

        # Use live measurement as primary comparison when available
        disnet_lat = disnet_lat_live if disnet_lat_live < float("inf") else disnet_lat_csv
        modnn_lat  = modnn_lat_live if modnn_lat_live < float("inf") else modnn_lat_csv

        improvement_vs_disnet = (disnet_lat - rl_latency_s) / disnet_lat * 100.0 if disnet_lat > 0 else 0.0
        improvement_vs_modnn = (modnn_lat - rl_latency_s) / modnn_lat * 100.0 if modnn_lat > 0 else 0.0

        all_results[net_id] = {
            "rl_latency_s": rl_latency_s,
            "rl_latency_ms": stats["mean_latency"],
            "disnet_latency_live_s": disnet_lat_live,
            "disnet_latency_csv_s": disnet_lat_csv,
            "modnn_latency_live_s": modnn_lat_live,
            "modnn_latency_csv_s": modnn_lat_csv,
            "improvement_vs_disnet_pct": improvement_vs_disnet,
            "improvement_vs_modnn_pct": improvement_vs_modnn,
        }

        print(f"\n=== Network {net_id} ({num_nodes} nodes) ===")
        print(f"  RL Agent:      {rl_latency_s:.4f} s  ({stats['mean_latency']:.2f} ms)  "
              f"[avg {stats.get('mean_distinct_nodes', 0):.1f} distinct nodes]")
        if disnet_lat_live < float("inf"):
            print(f"  DiSNet-Live:   {disnet_lat_live:.4f} s  (actual GPU)")
        if modnn_lat_live < float("inf"):
            print(f"  MODNN-Live:    {modnn_lat_live:.4f} s  (actual GPU)")
        print(f"  DiSNet-CSV:    {disnet_lat_csv:.4f} s  (from logs)")
        print(f"  MODNN-CSV:     {modnn_lat_csv:.4f} s  (from logs)")
        beat_disnet = "✓ BETTER" if rl_latency_s < disnet_lat else "✗ WORSE"
        beat_modnn = "✓ BETTER" if rl_latency_s < modnn_lat else "✗ WORSE"
        print(f"  vs DiSNet: {improvement_vs_disnet:+.1f}%  [{beat_disnet}]")
        print(f"  vs MODNN:  {improvement_vs_modnn:+.1f}%  [{beat_modnn}]")

    # Summary
    print("\n" + "=" * 80)
    print("  SUMMARY")
    print("=" * 80)
    all_beat_disnet = True
    for net_id, res in sorted(all_results.items()):
        dl = res["disnet_latency_live_s"] if res["disnet_latency_live_s"] < float("inf") \
             else res["disnet_latency_csv_s"]
        ml = res.get("modnn_latency_live_s", float("inf"))
        ml_str = f"{ml:.4f}s" if ml < float("inf") else "N/A"
        status = "✓" if res["rl_latency_s"] < dl else "✗"
        print(f"  Network {net_id}: RL={res['rl_latency_s']:.4f}s  "
              f"DiSNet(live)={res['disnet_latency_live_s']:.4f}s  "
              f"MODNN(live)={ml_str}  "
              f"DiSNet(csv)={res['disnet_latency_csv_s']:.4f}s  "
              f"MODNN(csv)={res['modnn_latency_csv_s']:.4f}s  [{status}]")
        if res["rl_latency_s"] >= dl:
            all_beat_disnet = False

    if all_beat_disnet:
        print("\n  ★ RL AGENT BEATS DiSNet ON ALL NETWORKS! ★")
    else:
        beaten = sum(1 for r in all_results.values()
                     if r["rl_latency_s"] < (r["disnet_latency_live_s"]
                        if r["disnet_latency_live_s"] < float("inf")
                        else r["disnet_latency_csv_s"]))
        print(f"\n  RL agent beats DiSNet on {beaten}/{len(all_results)} networks.")
    print("=" * 80)

    # ── Generate plots ──
    beaten = sum(1 for r in all_results.values()
                 if r["rl_latency_s"] < (r["disnet_latency_live_s"]
                    if r["disnet_latency_live_s"] < float("inf")
                    else r["disnet_latency_csv_s"]))
    if beaten > 0:
        print("\n  Generating comparison plots …")
        try:
            plot_comparison(all_results)
            print(f"  Plots saved to {PLOT_DIR}/")
        except Exception as exc:
            logger.warning("Plotting failed: %s", exc)
            import traceback
            traceback.print_exc()
    else:
        print("  (Skipping plots — RL agent did not beat DiSNet on any network.)")

    return all_results


# ─────────────────────────────────────────────────
# Main (single-network)
# ─────────────────────────────────────────────────

def main(
    model_path: str = str(BEST_MODEL_PATH),
    episodes: int = EVAL_EPISODES,
    seed: int = SEED,
    device: str = DEVICE,
    verbose: bool = False,
    use_offline: bool = False,
    disnet_network: bool = False,
    all_networks: bool = False,
    live_disnet: bool = True,
    disnet_runs: int = 3,
):
    set_seed(seed)

    if all_networks:
        return main_all_networks(
            model_path=model_path,
            episodes=episodes,
            seed=seed,
            device=device,
            verbose=verbose,
            use_offline=use_offline,
            live_disnet=live_disnet,
            disnet_runs=disnet_runs,
        )

    if disnet_network:
        from profiling import generate_profiles_from_disnet_graph
        node_profiles, link_profiles = generate_profiles_from_disnet_graph(
            DISNET_GRAPH_PATH,
            max_bandwidth_cap=DISNET_BW_CAP,
        )
        num_nodes = len(node_profiles)
        logger.info("DiSNet network mode: %d nodes from %s", num_nodes, DISNET_GRAPH_PATH)
        env = SplitEnv(
            num_nodes=num_nodes,
            max_chunks=num_nodes,
            use_offline_profiles=use_offline,
            seed=seed,
            inject_node_profiles=node_profiles,
            inject_link_profiles=link_profiles,
            network_id=0,
        )
        # Use DiSNet-network checkpoint if no explicit model_path was given
        disnet_ckpt = CHECKPOINT_DIR / "disnet_network" / "ppo_best.pt"
        if model_path == str(BEST_MODEL_PATH) and disnet_ckpt.exists():
            model_path = str(disnet_ckpt)
            logger.info("Auto-selected DiSNet-network checkpoint: %s", model_path)
    else:
        env = SplitEnv(use_offline_profiles=use_offline, seed=seed)
    obs_d = state_dim(env.num_nodes, env.max_groups)
    ac = ActorCritic(obs_d, env.spec_action)

    # Load checkpoint
    ckpt = Path(model_path)
    if ckpt.exists():
        ac.load_state_dict(torch.load(ckpt, map_location=device, weights_only=True))
        logger.info("Loaded model from %s", ckpt)
    else:
        logger.warning("Checkpoint %s not found – evaluating untrained model.", ckpt)

    ac = ac.to(device)

    # ── Trained policy ──
    logger.info("=== Evaluating trained policy (%d episodes) ===", episodes)
    trained_stats = evaluate_policy(ac, env, episodes=episodes, device=device)
    logger.info(
        "Trained  |  latency: %.2f ± %.2f ms  (min=%.2f, max=%.2f)  "
        "reward=%.4f  nodes=%.1f  hub=%d",
        trained_stats["mean_latency"],
        trained_stats["std_latency"],
        trained_stats["min_latency"],
        trained_stats["max_latency"],
        trained_stats["mean_reward"],
        trained_stats.get("mean_distinct_nodes", 0),
        trained_stats.get("hub_mode", -1),
    )

    # ── Random baseline ──
    logger.info("=== Evaluating random baseline (%d episodes) ===", episodes)
    random_stats = evaluate_random_baseline(env, episodes=episodes)
    logger.info(
        "Random   |  latency: %.2f ± %.2f ms  (min=%.2f, max=%.2f)  reward=%.4f",
        random_stats["mean_latency"],
        random_stats["std_latency"],
        random_stats["min_latency"],
        random_stats["max_latency"],
        random_stats["mean_reward"],
    )

    # ── DiSNet / MODNN baselines from CSV logs ──
    try:
        from baseline_disnet import get_baseline_latencies
        baselines = get_baseline_latencies()
        logger.info("=== DiSNet / MODNN baselines (from CSV experiments) ===")
        for net_id in sorted(baselines.keys()):
            for method, lat_s in baselines[net_id].items():
                logger.info(
                    "  Network %d  %-7s |  latency: %.4f s  (%.2f ms)",
                    net_id, method, lat_s, lat_s * 1000.0,
                )
    except Exception as exc:
        logger.warning("Could not load CSV baselines: %s", exc)
        baselines = {}

    # ── Improvement ──
    if random_stats["mean_latency"] > 0:
        improvement = (
            (random_stats["mean_latency"] - trained_stats["mean_latency"])
            / random_stats["mean_latency"]
            * 100.0
        )
    else:
        improvement = 0.0
    logger.info("Latency improvement over random: %.1f %%", improvement)

    # ── Verbose per-episode details ──
    if verbose:
        logger.info("--- Per-episode details (first 10) ---")
        for i, d in enumerate(trained_stats["details"][:10]):
            gs = d["group_sizes"]
            ch = d["chunks"]
            asgn = d["assignment"]
            # Count active (non-empty) groups
            active_groups = [(g, gs[g], ch[g], asgn[g])
                            for g in range(len(gs)) if gs[g] > 0]
            n_active = len(active_groups)
            hub = d.get("hub_node", -1)
            logger.info(
                "  ep %d  latency=%.2f ms  active_groups=%d  hub=%d",
                i, d["latency_ms"], n_active, hub,
            )
            layer_offset = 0
            for g_idx, g_size, g_chunks, g_assign in active_groups:
                layer_end = layer_offset + g_size
                logger.info(
                    "    group %d: layers [%d-%d) (%d layers), %d chunks, nodes=%s",
                    g_idx, layer_offset, layer_end, g_size, g_chunks, g_assign,
                )
                layer_offset = layer_end

    return trained_stats, random_stats


# ──────────────────────────────────────────────────
# CLI
# ──────────────────────────────────────────────────

def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate split-inference agent")
    parser.add_argument("--model", type=str, default=str(BEST_MODEL_PATH))
    parser.add_argument("--episodes", type=int, default=EVAL_EPISODES)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--device", type=str, default=DEVICE)
    parser.add_argument("--verbose", action="store_true")
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--disnet-network", action="store_true",
                        help="Evaluate on DiSNet's network0 topology")
    parser.add_argument("--all-networks", action="store_true",
                        help="Evaluate on ALL 4 DiSNet networks and compare")
    parser.add_argument("--no-live-disnet", action="store_true",
                        help="Skip live DiSNet inference (use CSV only)")
    parser.add_argument("--disnet-runs", type=int, default=3,
                        help="Number of live DiSNet inference runs to average")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    main(
        model_path=args.model,
        episodes=args.episodes,
        seed=args.seed,
        device=args.device,
        verbose=args.verbose,
        use_offline=args.offline,
        disnet_network=args.disnet_network,
        all_networks=args.all_networks,
        live_disnet=not args.no_live_disnet,
        disnet_runs=args.disnet_runs,
    )
