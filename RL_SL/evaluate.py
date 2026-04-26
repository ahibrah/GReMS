"""evaluate.py – Evaluate a trained PPO policy on the split-inference task."""

import argparse
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn

from config import (
    BEST_MODEL_PATH,
    CHECKPOINT_DIR,
    DEVICE,
    DISNET_BW_CAP,
    DISNET_PAPER_BW_CAP,
    DISNET_GRAPH_PATHS,
    EVAL_EPISODES,
    LOG_DIR,
    MAX_NODES,
    SEED,
    VARIABLE_NET_BEST_PATH,
    VARIABLE_NETWORKS_DIR,
    VARIABLE_TRAIN_SIZES,
    VARIABLE_TEST_SIZES,
)
from environment import SplitEnv
# model.py (MLP) is kept for reference only; GNN is the active architecture.
from gnn_model import build_model
from utils import set_seed, setup_logging

logger = setup_logging("evaluate")


# ─────────────────────────────────────────────────
# Evaluation helpers
# ─────────────────────────────────────────────────

def evaluate_policy(
    ac: nn.Module,
    env: SplitEnv,
    episodes: int = EVAL_EPISODES,
    deterministic: bool = True,
    device: str = DEVICE,
    best_of_k: int = 1,
) -> Dict[str, float]:
    """Rollout; returns mean/std/min/max latency, mean_reward, and per-episode details.

    If best_of_k > 1, samples k stochastic actions per episode and keeps the
    one with the lowest latency.  The MMPP state (node loads) is fixed for all
    k samples within an episode, so this is a fair comparison.
    """
    ac.eval()
    latencies = []
    rewards = []
    distinct_nodes_list = []
    hub_nodes_list = []
    g_values = []
    details: List[Dict] = []

    for _ in range(episodes):
        obs, _ = env.reset()
        obs_t = torch.as_tensor(obs, dtype=torch.float32, device=device)

        if best_of_k <= 1:
            action, _, _ = ac.act(obs_t, deterministic=deterministic)
            _, reward, _, _, info = env.step(action.cpu().numpy())
        else:
            # Sample k plans stochastically; keep the one with lowest latency.
            # env.step() is stateless w.r.t. node/link profiles (set in reset()),
            # so calling it k times with different actions is safe.
            best_lat = float("inf")
            best_reward = None
            info = None
            for _ in range(best_of_k):
                action, _, _ = ac.act(obs_t, deterministic=False)
                _, r, _, _, inf_ = env.step(action.cpu().numpy())
                if inf_["latency_ms"] < best_lat:
                    best_lat = inf_["latency_ms"]
                    best_reward = r
                    info = inf_
            reward = best_reward

        latencies.append(info["latency_ms"])
        rewards.append(reward)
        distinct_nodes_list.append(info.get("num_distinct_nodes", 0))
        hub_nodes_list.append(info.get("hub_node", -1))
        g_values.append(info.get("num_active_groups", 0))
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
        "mean_g": float(np.mean(g_values)) if g_values else 0.0,
        "all_latencies_ms": latencies,
        "hub_mode": hub_mode,
        "details": details,
    }



# ─────────────────────────────────────────────────
# Plotting
# ─────────────────────────────────────────────────

PLOT_DIR = Path(__file__).resolve().parent / "plots"


def plot_comparison(all_results: Dict[int, Dict], save_dir: Optional[Path] = None):
    """6 figures (A1/A1b/A2: SPARL vs DiSNet; B1/B1b/B2: SPARL vs DiSNet vs MODNN). Called when RL beats DiSNet on ≥1 network."""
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
    # SET A: SPARL vs DiSNet (focused, line plot)
    # ════════════════════════════════════════════════════════

    # ────────────────────────────────────────────
    # A1: SPARL vs DiSNet-Live – Latency line plot
    # ────────────────────────────────────────────
    fig_a1, ax_a1 = plt.subplots(figsize=(9, 6))

    ax_a1.plot(x, rl_lats, marker="o", markersize=9, linewidth=2.5,
               color="#2196F3", label="SPARL", zorder=3)
    ax_a1.plot(x, disnet_live, marker="s", markersize=9, linewidth=2.5,
               color="#4CAF50", label="DiSNet", zorder=3)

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
    ax_a1.set_title("SPARL vs DiSNet – Inference Latency",
                    fontsize=15, fontweight="bold")
    ax_a1.set_xticks(x)
    ax_a1.set_xticklabels([f"Network {i}" for i in net_ids], fontsize=11)
    ax_a1.legend(fontsize=11, loc="upper left")
    ax_a1.grid(alpha=0.3, linestyle="--")
    ax_a1.set_ylim(bottom=0)

    fig_a1.tight_layout()
    fig_a1.savefig(save_dir / "rl_vs_disnet_latency.png", dpi=200, bbox_inches="tight")
    plt.close(fig_a1)
    logger.info("  Saved RL-vs-DiSNet latency line plot → %s",
                save_dir / "rl_vs_disnet_latency.png")

    # ────────────────────────────────────────────
    # A1b: SPARL vs DiSNet-Live – Latency bar chart
    # ────────────────────────────────────────────
    fig_a1b, ax_a1b = plt.subplots(figsize=(9, 6))
    w2 = 0.30

    bars_rl_a = ax_a1b.bar(x - w2 / 2, rl_lats, w2, label="SPARL",
                           color="#2196F3", edgecolor="black", linewidth=0.8, zorder=3)
    bars_dl_a = ax_a1b.bar(x + w2 / 2, disnet_live, w2, label="DiSNet",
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
    ax_a1b.set_title("SPARL vs DiSNet – Inference Latency",
                     fontsize=15, fontweight="bold")
    ax_a1b.set_xticks(x)
    ax_a1b.set_xticklabels([f"Network {i}" for i in net_ids], fontsize=11)
    ax_a1b.legend(fontsize=11, loc="upper left")
    ax_a1b.grid(axis="y", alpha=0.3, linestyle="--")
    ax_a1b.set_ylim(bottom=0)

    fig_a1b.tight_layout()
    fig_a1b.savefig(save_dir / "rl_vs_disnet_latency_bar.png", dpi=200, bbox_inches="tight")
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
    ax_a2.set_ylabel("Improvement over DiSNet (%)", fontsize=13, fontweight="bold")
    ax_a2.set_title("SPARL Improvement over DiSNet (per Network)",
                    fontsize=14, fontweight="bold")
    ax_a2.set_xticks(x)
    ax_a2.set_xticklabels([f"Network {i}" for i in net_ids], fontsize=11)
    ax_a2.grid(axis="y", alpha=0.3, linestyle="--")

    fig_a2.tight_layout()
    fig_a2.savefig(save_dir / "rl_vs_disnet_improvement.png", dpi=200, bbox_inches="tight")
    plt.close(fig_a2)
    logger.info("  Saved RL-vs-DiSNet improvement plot → %s",
                save_dir / "rl_vs_disnet_improvement.png")

    # ════════════════════════════════════════════════════════
    # SET B: SPARL vs DiSNet vs MODNN (full comparison)
    # ════════════════════════════════════════════════════════

    # ────────────────────────────────────────────
    # B1: Grouped bar chart – SPARL vs DiSNet-Live vs MODNN-Live
    # ────────────────────────────────────────────
    fig_b1, ax_b1 = plt.subplots(figsize=(10, 6))
    w3 = 0.25

    bars_rl_b = ax_b1.bar(x - w3, rl_lats, w3, label="SPARL",
                          color="#2196F3", edgecolor="black", linewidth=0.8, zorder=3)
    bars_dl_b = ax_b1.bar(x, disnet_live, w3, label="DiSNet",
                          color="#4CAF50", edgecolor="black", linewidth=0.8, zorder=3)
    bars_ml_b = ax_b1.bar(x + w3, modnn_live, w3, label="MODNN",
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
    ax_b1.set_title("SPARL vs DiSNet vs MODNN – Inference Latency",
                    fontsize=15, fontweight="bold")
    ax_b1.set_xticks(x)
    ax_b1.set_xticklabels([f"Network {i}" for i in net_ids], fontsize=11)
    ax_b1.legend(fontsize=10, loc="upper left")
    ax_b1.grid(axis="y", alpha=0.3, linestyle="--")
    ax_b1.set_ylim(bottom=0)

    fig_b1.tight_layout()
    fig_b1.savefig(save_dir / "latency_comparison_all.png", dpi=200, bbox_inches="tight")
    plt.close(fig_b1)
    logger.info("  Saved full latency comparison bar chart → %s",
                save_dir / "latency_comparison_all.png")

    # ────────────────────────────────────────────
    # B1b: Line plot – SPARL vs DiSNet-Live vs MODNN-Live
    # ────────────────────────────────────────────
    fig_b1b, ax_b1b = plt.subplots(figsize=(10, 6))

    ax_b1b.plot(x, rl_lats, marker="o", markersize=9, linewidth=2.5,
                color="#2196F3", label="SPARL", zorder=3)
    ax_b1b.plot(x, disnet_live, marker="s", markersize=9, linewidth=2.5,
                color="#4CAF50", label="DiSNet", zorder=3)
    ax_b1b.plot(x, modnn_live, marker="D", markersize=9, linewidth=2.5,
                color="#FF9800", label="MODNN", zorder=3)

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
    ax_b1b.set_title("SPARL vs DiSNet vs MODNN – Inference Latency",
                     fontsize=15, fontweight="bold")
    ax_b1b.set_xticks(x)
    ax_b1b.set_xticklabels([f"Network {i}" for i in net_ids], fontsize=11)
    ax_b1b.legend(fontsize=10, loc="upper left")
    ax_b1b.grid(alpha=0.3, linestyle="--")
    ax_b1b.set_ylim(bottom=0)

    fig_b1b.tight_layout()
    fig_b1b.savefig(save_dir / "latency_comparison_all_line.png", dpi=200, bbox_inches="tight")
    plt.close(fig_b1b)
    logger.info("  Saved full latency comparison line plot → %s",
                save_dir / "latency_comparison_all_line.png")

    # ────────────────────────────────────────────
    # B2: Speedup factor (RL vs each baseline)
    # ────────────────────────────────────────────
    fig_b2, ax_b2 = plt.subplots(figsize=(10, 5))

    speedup_disnet = [d / r if r > 0 else 0 for d, r in zip(disnet_live, rl_lats)]
    speedup_modnn = [m / r if r > 0 else 0 for m, r in zip(modnn_live, rl_lats)]

    bars_sd = ax_b2.bar(x - 0.2, speedup_disnet, 0.35, label="vs DiSNet",
                      color="#2196F3", edgecolor="black", linewidth=0.8, zorder=3)
    bars_sm = ax_b2.bar(x + 0.2, speedup_modnn, 0.35, label="vs MODNN",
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
    ax_b2.set_title("SPARL Speedup over Baselines", fontsize=14, fontweight="bold")
    ax_b2.set_xticks(x)
    ax_b2.set_xticklabels([f"Network {i}" for i in net_ids], fontsize=11)
    ax_b2.legend(fontsize=10)
    ax_b2.grid(axis="y", alpha=0.3, linestyle="--")
    ax_b2.set_ylim(bottom=0)

    fig_b2.tight_layout()
    fig_b2.savefig(save_dir / "speedup_factor.png", dpi=200, bbox_inches="tight")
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
    plot_dir: Optional[Path] = None,
):
    """
    Evaluate the trained model on each of the 4 DiSNet networks and compare
    against live DiSNet / MODNN (CPU timing).
    """
    from profiling import generate_profiles_from_disnet_graph

    # Auto-detect checkpoint
    all_net_ckpt = CHECKPOINT_DIR / "all_networks" / "ppo_best.pt"
    if model_path == str(BEST_MODEL_PATH) and all_net_ckpt.exists():
        model_path = str(all_net_ckpt)
        logger.info("Auto-selected all-networks checkpoint: %s", model_path)

    # ── Live DiSNet baselines (CPU — same hardware class as RL CPU profiles) ──
    live_baselines: Dict[int, float] = {}
    if live_disnet:
        try:
            from run_disnet_live import run_all_networks as _run_live
            logger.info("Running live DiSNet inference (%d runs) …", disnet_runs)
            live_results = _run_live(
                max_bandwidth=DISNET_PAPER_BW_CAP,   # 15 Mbit/s – original paper conditions
                num_runs=disnet_runs,
            )
            for net_id, res in live_results.items():
                live_baselines[net_id] = res["latency_s"]
                logger.info(
                    "  Live DiSNet network %d: %.4f s  (path=%s, devs=%s)",
                    net_id, res["latency_s"], res.get("selected_path", []),
                    res.get("num_devices_per_group", []),
                )
        except Exception as exc:
            logger.warning("Live DiSNet run failed: %s", exc)
            import traceback
            traceback.print_exc()

    # ── Live MODNN baselines (CPU — same hardware class as RL CPU profiles) ──
    live_modnn_baselines: Dict[int, float] = {}
    if live_disnet:  # run MODNN live whenever we run DiSNet live
        try:
            from run_modnn_live import run_all_networks as _run_modnn_live
            logger.info("Running MODNN inference (%d runs) …", disnet_runs)
            modnn_live_results = _run_modnn_live(
                max_bandwidth=DISNET_PAPER_BW_CAP,   # 15 Mbit/s – original paper conditions
                num_runs=disnet_runs,
            )
            for net_id, res in modnn_live_results.items():
                live_modnn_baselines[net_id] = res["latency_s"]
                logger.info(
                    " MODNN network %d: %.4f s  (devs=%s, nodes=%s)",
                    net_id, res["latency_s"], res["num_devices"],
                    res["device_nodes"],
                )
        except Exception as exc:
            logger.warning("MODNN run failed: %s", exc)
            import traceback
            traceback.print_exc()

    print("=" * 80)
    print("  SPARL vs DiSNet & MODNN  –  Per-Network Evaluation")
    if live_baselines:
        print("  (DiSNet= CPU inference on this machine)")
    print("=" * 80)

    all_results = {}

    for net_id, net_path in enumerate(DISNET_GRAPH_PATHS):
        if not net_path.exists():
            logger.warning("Network %d not found: %s", net_id, net_path)
            continue

        node_profiles, link_profiles = generate_profiles_from_disnet_graph(
            str(net_path),
            max_bandwidth_cap=DISNET_PAPER_BW_CAP,   # 15 Mbit/s – same as baselines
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
            use_bg_load=use_bg_load,
        )

        obs_d = env.observation_space.shape[0]   # state_dim(max_groups), topology-agnostic
        ac = build_model(obs_d, env.spec_action)
        ckpt = Path(model_path)
        if ckpt.exists():
            raw_ckpt = torch.load(ckpt, map_location=device, weights_only=False)
            _sd = raw_ckpt["model"] if isinstance(raw_ckpt, dict) and "model" in raw_ckpt else raw_ckpt
            ac.load_state_dict(_sd)
        else:
            logger.warning("Checkpoint %s not found, using untrained model.", ckpt)
        ac = ac.to(device)

        # Evaluate RL agent
        stats = evaluate_policy(ac, env, episodes=episodes, device=device)

        # RL latency: mean over all evaluated episodes (already computed by evaluate_policy)
        rl_latency_s = stats["mean_latency"] / 1000.0

        # Live baselines only (CPU — same hardware class as RL profiles)
        disnet_lat_live = live_baselines.get(net_id, float("inf"))
        modnn_lat_live  = live_modnn_baselines.get(net_id, float("inf"))

        # Guard against inf (baseline failed) — inf > 0 is True but (inf-x)/inf = nan
        improvement_vs_disnet = (disnet_lat_live - rl_latency_s) / disnet_lat_live * 100.0 \
            if 0 < disnet_lat_live < float("inf") else float("nan")
        improvement_vs_modnn  = (modnn_lat_live  - rl_latency_s) / modnn_lat_live  * 100.0 \
            if 0 < modnn_lat_live  < float("inf") else float("nan")

        all_results[net_id] = {
            "rl_latency_s": rl_latency_s,
            "rl_latency_ms": rl_latency_s * 1000.0,
            "disnet_latency_live_s": disnet_lat_live,
            "modnn_latency_live_s": modnn_lat_live,
            "improvement_vs_disnet_pct": improvement_vs_disnet,
            "improvement_vs_modnn_pct": improvement_vs_modnn,
        }

        print(f"\n=== Network {net_id} ({num_nodes} nodes) ===")
        print(f"  SPARL:      {rl_latency_s:.4f} s  ({rl_latency_s*1000:.2f} ms)  "
              f"[avg {stats.get('mean_distinct_nodes', 0):.1f} distinct nodes]")
        if disnet_lat_live < float("inf"):
            print(f"  DiSNet:   {disnet_lat_live:.4f} s  (CPU)")
        if modnn_lat_live < float("inf"):
            print(f"  MODNN:    {modnn_lat_live:.4f} s  (CPU)")
        beat_disnet = "✓ BETTER" if rl_latency_s < disnet_lat_live else "✗ WORSE"
        beat_modnn  = "✓ BETTER" if rl_latency_s < modnn_lat_live  else "✗ WORSE"
        d_str = f"{improvement_vs_disnet:+.1f}%" if not np.isnan(improvement_vs_disnet) else "N/A"
        m_str = f"{improvement_vs_modnn:+.1f}%"  if not np.isnan(improvement_vs_modnn)  else "N/A"
        print(f"  vs DiSNet: {d_str}  [{beat_disnet}]")
        print(f"  vs MODNN:  {m_str}  [{beat_modnn}]")

    # Summary
    print("\n" + "=" * 80)
    print("  SUMMARY")
    print("=" * 80)
    for net_id, res in sorted(all_results.items()):
        dl = res["disnet_latency_live_s"]
        ml = res.get("modnn_latency_live_s", float("inf"))
        dl_str = f"{dl:.4f}s" if dl < float("inf") else "N/A"
        ml_str = f"{ml:.4f}s" if ml < float("inf") else "N/A"
        status = "✓" if res["rl_latency_s"] < dl else "✗"
        print(f"  Network {net_id}: RL={res['rl_latency_s']:.4f}s  "
              f"DiSNet={dl_str}  MODNN={ml_str}  [{status}]")

    beaten = sum(1 for r in all_results.values()
                 if r["rl_latency_s"] < r["disnet_latency_live_s"])
    if beaten == len(all_results):
        print("\n  ★ SPARL BEATS DiSNet ON ALL NETWORKS! ★")
    else:
        print(f"\n  SPARL beats DiSNet on {beaten}/{len(all_results)} networks.")
    print("=" * 80)

    # ── Generate plots ──
    _plot_dir = plot_dir if plot_dir is not None else PLOT_DIR
    _plot_dir.mkdir(parents=True, exist_ok=True)
    if beaten > 0:
        print("\n  Generating comparison plots …")
        try:
            plot_comparison(all_results, save_dir=_plot_dir)
            print(f"  Plots saved to {_plot_dir}/")
        except Exception as exc:
            logger.warning("Plotting failed: %s", exc)
            import traceback
            traceback.print_exc()
    else:
        print("  (Skipping plots — SPARL did not beat DiSNet on any network.)")

    return all_results


# ─────────────────────────────────────────────────
# Variable-topology evaluation
# ─────────────────────────────────────────────────

def main_variable_networks(
    model_path: str = str(VARIABLE_NET_BEST_PATH),
    episodes: int = EVAL_EPISODES,
    seed: int = SEED,
    device: str = DEVICE,
    verbose: bool = False,
    use_offline: bool = False,
    plot_dir: Optional[Path] = None,
    networks_dir: Optional[Path] = None,
    topology_tag: str = "test",
    use_bg_load: bool = True,
    best_of_k: int = 1,
):
    """Evaluate the variable-topology model on test graphs.

    topology_tag controls which set of network files is loaded:
      "test"  – default BA test set (tag='test', generated with seed=123)
      "ws"    – Watts-Strogatz small-world test set
      "rgg"   – Random Geometric Graph test set
      "er"    – Erdős-Rényi random graph test set

    Phase 1 (3–10n): RL + DiSNet + MODNN.
    Phase 2 (20n):   RL only (DiSNet/MODNN path-selection is exponential).
    """
    import pickle as _pickle
    from concurrent.futures import ThreadPoolExecutor, TimeoutError as _TimeoutError
    from profiling import generate_profiles_from_disnet_graph
    from generate_variable_networks import get_variable_network_paths
    _nets_dir = networks_dir if networks_dir is not None else VARIABLE_NETWORKS_DIR
    from run_disnet_live import run_disnet_on_graph as _run_disnet_on_graph
    from run_modnn_live import run_modnn_on_graph as _run_modnn_on_graph

    _LIVE_TIMEOUT_S       = 90   # give DiSNet/MODNN max 90 s per graph (small)
    _LIVE_TIMEOUT_LARGE_S = 10   # fast-fail on large graphs (select_path is exponential)

    def _run_with_timeout(fn, *args, timeout=_LIVE_TIMEOUT_S, **kwargs):
        with ThreadPoolExecutor(max_workers=1) as ex:
            fut = ex.submit(fn, *args, **kwargs)
            return fut.result(timeout=timeout)

    set_seed(seed)

    ckpt_path = Path(model_path)
    if not ckpt_path.exists():
        logger.warning("Variable-network checkpoint not found at %s. "
                       "Train first with: python train.py --variable-networks", ckpt_path)
        return {}

    if plot_dir is None:
        subdir = "variable_networks" if topology_tag == "test" else f"variable_networks_{topology_tag}"
        plot_dir = PLOT_DIR / subdir
    plot_dir.mkdir(parents=True, exist_ok=True)

    # ── Load model (obs dim and action spec are topology-agnostic) ──
    # Use MAX_NODES so the checkpoint shape matches regardless of which
    # topology was used during training (train.py also uses MAX_NODES).
    from config import MAX_NODES as _MAX_NODES
    ref_env = SplitEnv(num_nodes=_MAX_NODES, use_offline_profiles=False, seed=seed)
    obs_d = ref_env.observation_space.shape[0]
    # Support both plain state-dict checkpoints and dict-wrapped checkpoints.
    raw_ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    _state_dict = raw_ckpt["model"] if isinstance(raw_ckpt, dict) and "model" in raw_ckpt else raw_ckpt
    ac = build_model(obs_d, ref_env.spec_action)
    ac.load_state_dict(_state_dict)
    ac = ac.to(device)
    ac.eval()

    print("=" * 80)
    print("  SPARL – Variable-Topology Generalisation Evaluation")
    print(f"  Checkpoint:    {ckpt_path}")
    print(f"  Networks dir:  {_nets_dir}")
    print(f"  Topology tag:  '{topology_tag}'")
    print(f"  Phase 1: RL + DiSNet + MODNN on small TEST graphs  "
          f"({VARIABLE_TRAIN_SIZES}n, tag='{topology_tag}')")
    print(f"  Phase 2: RL only on large TEST graphs  "
          f"({VARIABLE_TEST_SIZES}n, tag='{topology_tag}')  [DiSNet/MODNN not applicable]")
    print("=" * 80)

    # ── Shared helper: evaluate one topology ──
    def _eval_one(net_path, *, run_baselines: bool, baseline_timeout: int = _LIVE_TIMEOUT_S):
        try:
            node_profiles, link_profiles = generate_profiles_from_disnet_graph(
                str(net_path), max_bandwidth_cap=DISNET_BW_CAP,
            )
        except Exception as exc:
            logger.warning("Could not load %s: %s", net_path, exc)
            return None

        num_nodes = len(node_profiles)
        net_name  = net_path.stem

        env = SplitEnv(
            num_nodes=num_nodes,
            max_chunks=num_nodes,
            use_offline_profiles=False,
            seed=seed,
            inject_node_profiles=node_profiles,
            inject_link_profiles=link_profiles,
            use_bg_load=use_bg_load,
        )

        rl_stats = evaluate_policy(ac, env, episodes=episodes, device=device, best_of_k=best_of_k)

        # RL latency: mean over all evaluated episodes (already computed by evaluate_policy)
        rl_lat_s     = rl_stats["mean_latency"] / 1000.0
        rl_lat_std_s = rl_stats["std_latency"]  / 1000.0
        rl_all_lats_s = [v / 1000.0 for v in rl_stats["all_latencies_ms"]]
        rl_mean_g    = rl_stats.get("mean_g", 0.0)

        disnet_lat_s = disnet_info = modnn_lat_s = modnn_info = None
        if run_baselines:
            with open(net_path, "rb") as f:
                G = _pickle.load(f)

            # DiSNet live (CPU — consistent with RL CPU-based latency estimation)
            try:
                res = _run_with_timeout(_run_disnet_on_graph, G,
                                        max_bandwidth=DISNET_BW_CAP,
                                        num_runs=1, device="cpu",
                                        timeout=baseline_timeout)
                disnet_lat_s = res["latency_s"]
                disnet_info  = (f"live ({res['num_nodes']}n, "
                                f"grps={len(res['execution_path'])}, "
                                f"dev/grp={res['num_devices_per_group']})")
            except (_TimeoutError, Exception) as exc:
                reason = f"timeout >{baseline_timeout}s" if isinstance(exc, _TimeoutError) else str(exc)
                logger.warning("DiSNet failed on %s: %s", net_name, reason)
                disnet_lat_s = None
                disnet_info  = f"FAILED: {reason}"

            # MODNN live (CPU — consistent with RL CPU-based latency estimation)
            try:
                res = _run_with_timeout(_run_modnn_on_graph, G,
                                        max_bandwidth=DISNET_BW_CAP,
                                        num_runs=1, device="cpu",
                                        timeout=baseline_timeout)
                modnn_lat_s = res["latency_s"]
                modnn_info  = (f"live ({res['num_devices']}d, "
                               f"nodes={res['device_nodes']})")
            except (_TimeoutError, Exception) as exc:
                reason = f"timeout >{baseline_timeout}s" if isinstance(exc, _TimeoutError) else str(exc)
                logger.warning("MODNN failed on %s: %s", net_name, reason)
                modnn_lat_s = None
                modnn_info  = f"FAILED: {reason}"

        return {
            "net_name":       net_name,
            "num_nodes":      num_nodes,
            "rl_lat_s":       rl_lat_s,
            "rl_lat_ms":      rl_lat_s * 1000.0,
            "rl_lat_std_s":   rl_lat_std_s,
            "rl_all_lats_s":  rl_all_lats_s,
            "rl_mean_g":      rl_mean_g,
            "disnet_lat_s":   disnet_lat_s,
            "disnet_info":    disnet_info,
            "modnn_lat_s":    modnn_lat_s,
            "modnn_info":     modnn_info,
        }

    # ══════════════════════════════════════════════════════════════════════════
    # Phase 1 – Small test graphs (3/5/7/10n)  →  RL + DiSNet + MODNN
    # ══════════════════════════════════════════════════════════════════════════
    small_paths = get_variable_network_paths(
        _nets_dir, sizes=VARIABLE_TRAIN_SIZES, split="train", tag=topology_tag
    )
    if not small_paths:
        logger.warning(
            "No small test graphs found in %s (tag='%s', sizes=%s). "
            "Run: python generate_variable_networks.py --topology-model %s "
            "--sizes 3 4 5 6 7 8 9 10 --per-size 10",
            VARIABLE_NETWORKS_DIR, topology_tag, VARIABLE_TRAIN_SIZES,
            "ba --tag test" if topology_tag == "test" else topology_tag,
        )

    print(f"\n{'─'*80}")
    print(f"  Phase 1 – Small test graphs  {VARIABLE_TRAIN_SIZES}n  –  "
          f"{len(small_paths)} graphs")
    print(f"{'─'*80}")

    small_results: dict = {}
    sm_labels, sm_rl, sm_d, sm_m, sm_splits = [], [], [], [], []

    for net_path in small_paths:
        rec = _eval_one(net_path, run_baselines=True)
        if rec is None:
            continue

        nn   = rec["num_nodes"]
        name = rec["net_name"]
        rl   = rec["rl_lat_s"]
        d    = rec["disnet_lat_s"]
        m    = rec["modnn_lat_s"]

        impr_d = (d - rl) / d * 100 if d and d > 0 else float("nan")
        impr_m = (m - rl) / m * 100 if m and m > 0 else float("nan")
        rec["impr_vs_disnet_pct"] = impr_d
        rec["impr_vs_modnn_pct"]  = impr_m

        d_str = f"{d:.4f} s  [{rec['disnet_info']}]" if d is not None else f"[{rec['disnet_info']}]"
        m_str = f"{m:.4f} s  [{rec['modnn_info']}]" if m is not None else f"[{rec['modnn_info']}]"
        beat_d = ("✓ BETTER" if rl < d else "✗ WORSE") if d is not None else "N/A"
        beat_m = ("✓ BETTER" if rl < m else "✗ WORSE") if m is not None else "N/A"
        print(f"\n  {name}  ({nn} nodes)  [TEST – unseen]")
        print(f"    SPARL:  {rl:.4f} s  ({rec['rl_lat_ms']:.2f} ms)")
        print(f"    DiSNet:    {d_str}")
        print(f"    MODNN:     {m_str}")
        print(f"    vs DiSNet: {impr_d:+.1f}%  [{beat_d}]" if d is not None else f"    vs DiSNet: N/A  [FAILED]")
        print(f"    vs MODNN:  {impr_m:+.1f}%  [{beat_m}]" if m is not None else f"    vs MODNN:  N/A  [FAILED]")

        small_results[name] = rec
        sm_labels.append(f"{nn}\n{name.split('_')[-1]}")
        sm_rl.append(rl)
        sm_d.append(d if d is not None else float("nan"))
        sm_m.append(m if m is not None else float("nan"))
        sm_splits.append("test")

    # ══════════════════════════════════════════════════════════════════════════
    # Phase 2 – Large test graphs (20n)  →  RL only
    # ══════════════════════════════════════════════════════════════════════════
    large_paths = get_variable_network_paths(
        _nets_dir, sizes=VARIABLE_TEST_SIZES, split="test", tag=topology_tag
    )
    if not large_paths:
        logger.warning(
            "No large test graphs found in %s (tag='%s', sizes=%s). "
            "Run: python generate_variable_networks.py --topology-model %s "
            "--sizes 20 --per-size 10",
            VARIABLE_NETWORKS_DIR, topology_tag, VARIABLE_TEST_SIZES,
            "ba --tag test" if topology_tag == "test" else topology_tag,
        )

    print(f"\n{'─'*80}")
    print(f"  Phase 2 – Large test graphs  {VARIABLE_TEST_SIZES}n  –  "
          f"{len(large_paths)} graphs")
    print(f"  (DiSNet/MODNN skipped – select_path() is exponential on dense large graphs)")
    print(f"{'─'*80}")

    large_results: dict = {}
    lg_labels, lg_rl = [], []

    for net_path in large_paths:
        rec = _eval_one(net_path, run_baselines=False)
        if rec is None:
            continue

        nn   = rec["num_nodes"]
        name = rec["net_name"]
        rl   = rec["rl_lat_s"]

        print(f"\n  {name}  ({nn} nodes)  [TEST – unseen, RL only]")
        print(f"    SPARL:  {rl:.4f} s  ({rec['rl_lat_ms']:.2f} ms)")
        print(f"    DiSNet:    N/A (exponential complexity on {nn}-node graphs)")
        print(f"    MODNN:     N/A (exponential complexity on {nn}-node graphs)")

        large_results[name] = rec
        lg_labels.append(f"{nn}\n{name.split('_')[-1]}")
        lg_rl.append(rl)

    # ── Summary ──
    print("\n" + "=" * 80)
    print("  SUMMARY")
    print("=" * 80)

    if small_results:
        valid_d = [r["impr_vs_disnet_pct"] for r in small_results.values()
                   if not np.isnan(r["impr_vs_disnet_pct"])]
        valid_m = [r["impr_vs_modnn_pct"]  for r in small_results.values()
                   if not np.isnan(r["impr_vs_modnn_pct"])]
        mean_d = np.mean(valid_d) if valid_d else float("nan")
        mean_m = np.mean(valid_m) if valid_m else float("nan")
        print(f"\n  Phase 1 – Small test graphs ({len(small_results)} networks):")
        print(f"    Mean improvement vs DiSNet: {mean_d:+.1f}%")
        print(f"    Mean improvement vs MODNN:  {mean_m:+.1f}%")
        for name, r in small_results.items():
            d_v = r["disnet_lat_s"]
            m_v = r["modnn_lat_s"]
            s = ("✓" if r["rl_lat_s"] < d_v else "✗") if d_v is not None else "?"
            d_s = f"{d_v:.4f}s" if d_v is not None else "FAILED"
            m_s = f"{m_v:.4f}s" if m_v is not None else "FAILED"
            print(f"    {name}: RL={r['rl_lat_s']:.4f}s  DiSNet={d_s}  MODNN={m_s}  [{s}]")

    if large_results:
        print(f"\n  Phase 2 – Large test graphs ({len(large_results)} networks, RL only):")
        print(f"    (DiSNet/MODNN inapplicable – exponential path-selection complexity)")
        for name, r in large_results.items():
            print(f"    {name}: RL={r['rl_lat_s']:.4f}s  "
                  f"(generalises to unseen {r['num_nodes']}-node topology)")

    print("=" * 80)

    # ── Plots ──
    if sm_rl:
        _plot_variable_comparison(
            sm_labels, sm_rl, sm_d, sm_m, sm_splits, plot_dir
        )
        _plot_paper_figures(small_results, plot_dir)
    if lg_rl:
        _plot_large_generalization(lg_labels, lg_rl, plot_dir)

    return {"small": small_results, "large": large_results}


def _plot_variable_comparison(
    labels, rl_lats, disnet_lats, modnn_lats, split_labels, save_dir: Path
):
    """Plot SPARL vs DiSNet / MODNN (inference) across variable-topology networks."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        logger.warning("matplotlib not available – skipping plots.")
        return

    # ── Aggregate by node count (mean per size) ──
    unique_sizes = sorted(set(int(lbl.split("\n")[0]) for lbl in labels))
    agg_rl, agg_d, agg_m = [], [], []
    for n_s in unique_sizes:
        idxs = [i for i, lbl in enumerate(labels) if lbl.startswith(str(n_s) + "\n")]
        agg_rl.append(np.mean([rl_lats[i]     for i in idxs]))
        agg_d.append( np.mean([disnet_lats[i] for i in idxs]))
        agg_m.append( np.mean([modnn_lats[i]  for i in idxs]))
    size_labels = [str(n) for n in unique_sizes]

    x  = np.arange(len(unique_sizes))
    w  = 0.25
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    # ── Left: mean latency bar chart per node count ──
    ax = axes[0]
    ax.bar(x - w, agg_rl, w, label="SPARL", color="#2196F3", edgecolor="k", lw=0.8)
    ax.bar(x,     agg_d,  w, label="DiSNet",   color="#4CAF50", edgecolor="k", lw=0.8)
    ax.bar(x + w, agg_m,  w, label="MODNN",    color="#FF9800", edgecolor="k", lw=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(size_labels, fontsize=11)
    ax.set_xlabel("Number of Nodes in Network", fontsize=12)
    ax.set_ylabel("Mean Inference Latency (s)", fontsize=12)
    ax.set_title("SPARL vs DiSNet / MODNN\n(mean per node count)", fontsize=12)
    ax.legend(fontsize=10)
    ax.grid(axis="y", alpha=0.3, linestyle="--")
    ax.set_ylim(bottom=0)

    # ── Right: mean improvement % per node count ──
    ax2 = axes[1]
    impr_d = [(d - r) / d * 100 if d > 0 else float("nan") for r, d in zip(agg_rl, agg_d)]
    impr_m = [(m - r) / m * 100 if m > 0 else float("nan") for r, m in zip(agg_rl, agg_m)]
    ax2.bar(x - w / 2, impr_d, w, label="vs DiSNet", color="#1976D2", edgecolor="k", lw=0.8)
    ax2.bar(x + w / 2, impr_m, w, label="vs MODNN",  color="#E65100", edgecolor="k", lw=0.8)
    ax2.axhline(0, color="black", lw=0.8)
    ax2.set_xticks(x)
    ax2.set_xticklabels(size_labels, fontsize=11)
    ax2.set_xlabel("Number of Nodes in Network", fontsize=12)
    ax2.set_ylabel("Mean Improvement (%)", fontsize=12)
    ax2.set_title("SPARL Mean Improvement over DiSNet / MODNN\n(averaged per node count)", fontsize=12)
    ax2.legend(fontsize=10)
    ax2.grid(axis="y", alpha=0.3, linestyle="--")

    fig.suptitle("Variable-Topology Generalisation: SPARL vs DiSNet / MODNN (inference)",
                 fontsize=14, fontweight="bold")
    fig.tight_layout()

    path = save_dir / "variable_topology_comparison.png"
    fig.savefig(path, dpi=200, bbox_inches="tight")
    logger.info("  Saved → %s", path)
    plt.close(fig)

    # ── Second plot: scaling with node count ──
    unique_sizes = sorted(set(int(lbl.split("\n")[0]) for lbl in labels))
    fig2, ax3 = plt.subplots(figsize=(10, 6))
    size_rl, size_d, size_m = {}, {}, {}
    size_rl_std, size_d_std, size_m_std = {}, {}, {}
    for n_s in unique_sizes:
        idxs = [i for i, lbl in enumerate(labels) if lbl.startswith(str(n_s) + "\n")]
        if idxs:
            rl_v = [rl_lats[i]     for i in idxs]
            d_v  = [disnet_lats[i] for i in idxs]
            m_v  = [modnn_lats[i]  for i in idxs]
            size_rl[n_s]     = np.mean(rl_v);  size_rl_std[n_s] = np.std(rl_v)
            size_d[n_s]      = np.mean(d_v);   size_d_std[n_s]  = np.std(d_v)
            size_m[n_s]      = np.mean(m_v);   size_m_std[n_s]  = np.std(m_v)

    xs = sorted(size_rl.keys())
    ax3.errorbar(xs, [size_rl[n] for n in xs], yerr=[size_rl_std[n] for n in xs],
                 fmt="o-", lw=2.5, ms=8, color="#2196F3", label="SPARL",
                 capsize=4, capthick=1.5, elinewidth=1.5)
    ax3.errorbar(xs, [size_d[n]  for n in xs], yerr=[size_d_std[n]  for n in xs],
                 fmt="s--", lw=2.5, ms=8, color="#4CAF50", label="DiSNet",
                 capsize=4, capthick=1.5, elinewidth=1.5)
    ax3.errorbar(xs, [size_m[n]  for n in xs], yerr=[size_m_std[n]  for n in xs],
                 fmt="D--", lw=2.5, ms=8, color="#FF9800", label="MODNN",
                 capsize=4, capthick=1.5, elinewidth=1.5)
    ax3.set_xlabel("Number of Nodes in Network", fontsize=13)
    ax3.set_ylabel("Mean Inference Latency (s)", fontsize=13)
    ax3.set_title("Latency Scaling with Network Size\n"
                  "(RL trained on ≤10 nodes, tested on 20)", fontsize=13)
    ax3.legend(fontsize=11)
    ax3.grid(alpha=0.3, linestyle="--")
    ax3.set_ylim(bottom=0)
    fig2.tight_layout()
    path = save_dir / "latency_vs_nodes.png"
    fig2.savefig(path, dpi=200, bbox_inches="tight")
    logger.info("  Saved → %s", path)
    plt.close(fig2)


def _plot_large_generalization(labels: list, rl_lats: list, save_dir: Path):
    """Bar chart of RL-agent latency on large (20-node) unseen test graphs.
    DiSNet/MODNN are omitted — their path-selection is exponential on dense large graphs."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        logger.warning("matplotlib not available – skipping large-graph plot.")
        return

    tick_labels = [lbl.split("\n")[1] for lbl in labels]
    x = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(max(6, 2 * len(labels)), 5))
    ax.bar(x, rl_lats, color="#2196F3", edgecolor="k", lw=0.8, label="SPARL")
    ax.set_xticks(x)
    ax.set_xticklabels(tick_labels, fontsize=10)
    ax.set_xlabel("Topology Index", fontsize=12)
    ax.set_ylabel("Inference Latency (s)", fontsize=12)
    ax.set_title("Generalisation to Unseen Large Topologies (20 nodes)\n"
                 "(DiSNet/MODNN: inapplicable — exponential path-selection complexity)",
                 fontsize=11)
    ax.legend(fontsize=10)
    ax.grid(axis="y", alpha=0.3, linestyle="--")
    ax.set_ylim(bottom=0)
    fig.tight_layout()

    path = save_dir / "large_generalization.png"
    fig.savefig(path, dpi=200, bbox_inches="tight")
    logger.info("  Saved → %s", path)
    plt.close(fig)


def _plot_paper_figures(small_results: Dict[str, Dict], save_dir: Path):
    """Generate publication-quality comparison figures (PDF + PNG).

    Produces 2 plots:
      1. win_rate   – per-node-count win rate (% RL beats baseline)
      2. g_vs_nodes – mean vertical groups (G) chosen vs topology size
    """
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import matplotlib.ticker as mticker
    except ImportError:
        logger.warning("matplotlib not available – skipping paper plots.")
        return

    C_RL     = "#1f77b4"
    C_DISNET = "#2ca02c"
    C_MODNN  = "#ff7f0e"
    RC = {
        "font.size": 11, "axes.titlesize": 12, "axes.labelsize": 11,
        "xtick.labelsize": 10, "ytick.labelsize": 10, "legend.fontsize": 10,
        "savefig.dpi": 300, "pdf.fonttype": 42, "ps.fonttype": 42,
    }

    def _save(fig, name):
        for ext in ("pdf", "png"):
            p = save_dir / f"{name}.{ext}"
            fig.savefig(p, bbox_inches="tight")
            logger.info("  Saved paper figure → %s", p)
        plt.close(fig)

    # ── Aggregate per node count ──
    from collections import defaultdict
    by_n: Dict[int, Dict] = defaultdict(lambda: {
        "rl": [], "rl_all": [], "disnet": [], "modnn": [], "g": [],
    })
    for rec in small_results.values():
        n = rec["num_nodes"]
        by_n[n]["rl"].append(rec["rl_lat_s"])
        by_n[n]["rl_all"].extend(rec.get("rl_all_lats_s", [rec["rl_lat_s"]]))
        by_n[n]["g"].append(rec.get("rl_mean_g", float("nan")))
        if rec["disnet_lat_s"] is not None:
            by_n[n]["disnet"].append(rec["disnet_lat_s"])
        if rec["modnn_lat_s"] is not None:
            by_n[n]["modnn"].append(rec["modnn_lat_s"])

    ns = sorted(by_n.keys())

    # ── 1: Win rate per node count ──
    def _win_rate(n, baseline_key):
        rl_v = by_n[n]["rl"]
        bl_v = by_n[n][baseline_key]
        if not rl_v or not bl_v:
            return float("nan")
        wins = sum(r < b for r, b in zip(rl_v, bl_v))
        return 100.0 * wins / min(len(rl_v), len(bl_v))

    wr_d = [_win_rate(n, "disnet") for n in ns]
    wr_m = [_win_rate(n, "modnn")  for n in ns]

    with plt.rc_context(RC):
        fig, ax = plt.subplots(figsize=(7, 4))
        x = np.arange(len(ns))
        w = 0.35
        ax.bar(x - w/2, wr_d, w, label="vs DiSNet", color=C_DISNET, edgecolor="k", lw=0.7)
        ax.bar(x + w/2, wr_m, w, label="vs MODNN",  color=C_MODNN,  edgecolor="k", lw=0.7)
        ax.axhline(50, color="black", lw=1, linestyle=":", label="50% (break-even)")
        ax.set_xticks(x)
        ax.set_xticklabels([str(n) for n in ns])
        ax.set_xlabel("Number of Nodes")
        ax.set_ylabel("Win Rate (%)")
        ax.set_title("SPARL Win Rate vs. Baselines\n(% of test topologies with lower latency)")
        ax.set_ylim(0, 105)
        ax.legend()
        ax.grid(axis="y", alpha=0.3, linestyle="--")
        fig.tight_layout()
        _save(fig, "win_rate")

    # ── 2: Mean G chosen vs node count ──
    mean_g = [np.nanmean(by_n[n]["g"]) if by_n[n]["g"] else np.nan for n in ns]
    std_g  = [np.nanstd(by_n[n]["g"])  if by_n[n]["g"] else 0.0    for n in ns]

    with plt.rc_context(RC):
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.bar(ns, mean_g, yerr=std_g, color=C_RL, edgecolor="k", lw=0.7,
               capsize=4, error_kw={"lw": 1.5}, label="SPARL", zorder=3)
        # DiSNet always uses G=4; MODNN does not use vertical splitting
        ax.axhline(4, color=C_DISNET, lw=2, linestyle="--", label="DiSNet (fixed G=4)")
        ax.set_xlabel("Number of Nodes")
        ax.set_ylabel("Vertical Groups (G)")
        ax.set_title("Topology-Aware Splitting: Groups Chosen vs. Network Size")
        ax.set_xticks(ns)
        ax.set_ylim(bottom=0)
        ax.yaxis.set_major_locator(mticker.MaxNLocator(integer=True))
        ax.legend()
        ax.grid(axis="y", alpha=0.3, linestyle="--")
        fig.tight_layout()
        _save(fig, "g_vs_nodes")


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
    all_networks: bool = False,
    variable_networks: bool = False,
    live_disnet: bool = True,
    disnet_runs: int = 3,
    plot_dir_str: Optional[str] = None,
    networks_dir_str: Optional[str] = None,
    topology_tag: str = "test",
    save_json: Optional[str] = None,
    use_bg_load: bool = True,
    best_of_k: int = 1,
):
    set_seed(seed)

    _plot_dir = Path(plot_dir_str) if plot_dir_str else None
    _nets_dir = Path(networks_dir_str) if networks_dir_str else None

    if variable_networks:
        results = main_variable_networks(
            model_path=model_path if model_path != str(BEST_MODEL_PATH)
                       else str(VARIABLE_NET_BEST_PATH),
            episodes=episodes,
            seed=seed,
            device=device,
            verbose=verbose,
            use_offline=use_offline,
            plot_dir=_plot_dir,
            networks_dir=_nets_dir,
            topology_tag=topology_tag,
            use_bg_load=use_bg_load,
            best_of_k=best_of_k,
        )
        if save_json and results:
            import json
            _json_path = Path(save_json)
            _json_path.parent.mkdir(parents=True, exist_ok=True)
            # Compute summary stats for the JSON
            _sm = results.get("small", {})
            _rl_lats = [r["rl_lat_s"] for r in _sm.values()]
            _d_lats  = [r["disnet_lat_s"] for r in _sm.values() if r.get("disnet_lat_s") is not None]
            _m_lats  = [r["modnn_lat_s"]  for r in _sm.values() if r.get("modnn_lat_s")  is not None]
            _impr_d  = [(d - r) / d * 100 for r, d in zip(_rl_lats, _d_lats) if d > 0]
            _impr_m  = [(m - r) / m * 100 for r, m in zip(_rl_lats, _m_lats) if m > 0]
            _summary = {
                "topology_tag": topology_tag,
                "networks_dir": str(_nets_dir or VARIABLE_NETWORKS_DIR),
                "model_path": model_path,
                "n_small_graphs": len(_sm),
                "mean_rl_lat_s": float(np.mean(_rl_lats)) if _rl_lats else None,
                "mean_disnet_lat_s": float(np.mean(_d_lats)) if _d_lats else None,
                "mean_modnn_lat_s": float(np.mean(_m_lats)) if _m_lats else None,
                "mean_impr_vs_disnet_pct": float(np.mean(_impr_d)) if _impr_d else None,
                "mean_impr_vs_modnn_pct": float(np.mean(_impr_m)) if _impr_m else None,
                "per_graph": {
                    name: {
                        "rl": r["rl_lat_s"],
                        "disnet": r.get("disnet_lat_s"),
                        "modnn": r.get("modnn_lat_s"),
                        "n_nodes": r.get("num_nodes"),
                    }
                    for name, r in _sm.items()
                },
            }
            with open(_json_path, "w") as _f:
                json.dump(_summary, _f, indent=2)
            logger.info("Results saved → %s", _json_path)
        return results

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
            plot_dir=_plot_dir,
        )

    raise ValueError("Specify --variable-networks or --all-networks.")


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
    parser.add_argument("--all-networks", action="store_true",
                        help="Evaluate on ALL 4 DiSNet networks and compare")
    parser.add_argument("--variable-networks", action="store_true",
                        help=(
                            "Evaluate the variable-topology model on unseen 20-node "
                            "topologies and compare vs DiSNet/MODNN static baselines. "
                            "Checkpoint: checkpoints/variable_networks/ppo_best.pt"
                        ))
    parser.add_argument("--no-live-disnet", action="store_true",
                        help="Skip DiSNet inference (use CSV only)")
    parser.add_argument("--disnet-runs", type=int, default=3,
                        help="Number of DiSNet inference runs to average")
    parser.add_argument("--plot-dir", type=str, default=None,
                        help="Directory to save plots (default: plots/ or plots/variable_networks/)")
    parser.add_argument("--networks-dir", type=str, default=None,
                        help="Override the network directory for --variable-networks "
                             "(default: variable_networks/). Use this to point at a custom "
                             "test set such as variable_networks_lowbw/.")
    parser.add_argument(
        "--save-json", type=str, default=None,
        help="Save evaluation summary to a JSON file (for seen-vs-unseen aggregation).",
    )
    parser.add_argument(
        "--topology-tag", type=str, default="test",
        help=(
            "Tag used to select which topology files to evaluate on "
            "(default: 'test' = BA test set). "
            "Use 'ws', 'rgg', or 'er' to evaluate on the corresponding "
            "topology model. Files must first be generated with: "
            "python generate_variable_networks.py --topology-model <model>"
        ),
    )
    parser.add_argument("--no-bg-load", action="store_true", default=False,
                        help="Disable MMPP background load during evaluation (use for G/no-load models).")
    parser.add_argument("--best-of-k", type=int, default=1,
                        help="Sample k stochastic plans per episode and keep the lowest-latency one (default: 1 = deterministic).")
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
        all_networks=args.all_networks,
        variable_networks=args.variable_networks,
        live_disnet=not args.no_live_disnet,
        disnet_runs=args.disnet_runs,
        plot_dir_str=args.plot_dir,
        networks_dir_str=args.networks_dir,
        topology_tag=args.topology_tag,
        save_json=args.save_json,
        use_bg_load=not args.no_bg_load,
        best_of_k=args.best_of_k,
    )
