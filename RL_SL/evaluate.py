"""evaluate.py – Evaluate a trained PPO policy on the split-inference task."""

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
from model import ActorCritic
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
    """Deterministic rollout; returns mean/std/min/max latency, mean_reward, and per-episode details."""
    ac.eval()
    latencies = []
    rewards = []
    distinct_nodes_list = []
    hub_nodes_list = []
    details: List[Dict] = []

    for _ in range(episodes):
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



# ─────────────────────────────────────────────────
# Plotting
# ─────────────────────────────────────────────────

PLOT_DIR = Path(__file__).resolve().parent / "plots"


def plot_comparison(all_results: Dict[int, Dict], save_dir: Optional[Path] = None):
    """6 figures (A1/A1b/A2: RL vs DiSNet; B1/B1b/B2: RL vs DiSNet vs MODNN). Called when RL beats DiSNet on ≥1 network."""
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
               color="#2196F3", label="RL Agent", zorder=3)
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
    ax_a1.set_title("RL Agent vs DiSNet – Inference Latency",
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
    # A1b: RL Agent vs DiSNet-Live – Latency bar chart
    # ────────────────────────────────────────────
    fig_a1b, ax_a1b = plt.subplots(figsize=(9, 6))
    w2 = 0.30

    bars_rl_a = ax_a1b.bar(x - w2 / 2, rl_lats, w2, label="RL Agent (Ours)",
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
    ax_a1b.set_title("RL Agent vs DiSNet – Inference Latency",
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
    ax_a2.set_title("RL Agent Improvement over DiSNet (per Network)",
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
    # SET B: RL Agent vs DiSNet vs MODNN (full comparison)
    # ════════════════════════════════════════════════════════

    # ────────────────────────────────────────────
    # B1: Grouped bar chart – RL vs DiSNet-Live vs MODNN-Live
    # ────────────────────────────────────────────
    fig_b1, ax_b1 = plt.subplots(figsize=(10, 6))
    w3 = 0.25

    bars_rl_b = ax_b1.bar(x - w3, rl_lats, w3, label="RL Agent (Ours)",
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
    ax_b1.set_title("RL Agent vs DiSNet vs MODNN – Inference Latency",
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
    # B1b: Line plot – RL vs DiSNet-Live vs MODNN-Live
    # ────────────────────────────────────────────
    fig_b1b, ax_b1b = plt.subplots(figsize=(10, 6))

    ax_b1b.plot(x, rl_lats, marker="o", markersize=9, linewidth=2.5,
                color="#2196F3", label="RL Agent", zorder=3)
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
    ax_b1b.set_title("RL Agent vs DiSNet vs MODNN – Inference Latency",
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
    ax_b2.set_title("RL Agent Speedup over Baselines", fontsize=14, fontweight="bold")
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
    print("  RL Agent vs DiSNet & MODNN  –  Per-Network Evaluation")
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
        )

        obs_d = env.observation_space.shape[0]   # state_dim(max_groups), topology-agnostic
        ac = ActorCritic(obs_d, env.spec_action)
        ckpt = Path(model_path)
        if ckpt.exists():
            try:
                ac.load_state_dict(torch.load(ckpt, map_location=device, weights_only=True))
            except RuntimeError as e:
                logger.warning("Checkpoint shape mismatch, loading compatible weights only: %s", e)
                saved_sd = torch.load(ckpt, map_location=device, weights_only=True)
                cur_sd   = ac.state_dict()
                compat   = {k: v for k, v in saved_sd.items()
                            if k in cur_sd and v.shape == cur_sd[k].shape}
                cur_sd.update(compat)
                ac.load_state_dict(cur_sd)
                logger.warning("Loaded %d/%d compatible weight tensors from checkpoint.",
                               len(compat), len(saved_sd))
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
        print(f"  RL Agent:      {rl_latency_s:.4f} s  ({rl_latency_s*1000:.2f} ms)  "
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
        print("\n  ★ RL AGENT BEATS DiSNet ON ALL NETWORKS! ★")
    else:
        print(f"\n  RL agent beats DiSNet on {beaten}/{len(all_results)} networks.")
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
        print("  (Skipping plots — RL agent did not beat DiSNet on any network.)")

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
):
    """Phase 1 (3/5/7/10n, tag='test'): RL + DiSNet + MODNN. Phase 2 (20n): RL only (DiSNet/MODNN exponential)."""
    import pickle as _pickle
    from concurrent.futures import ThreadPoolExecutor, TimeoutError as _TimeoutError
    from profiling import generate_profiles_from_disnet_graph
    from generate_variable_networks import get_variable_network_paths
    from run_disnet_live import run_disnet_on_graph as _run_disnet_on_graph
    from run_modnn_live import run_modnn_on_graph as _run_modnn_on_graph

    _LIVE_TIMEOUT_S = 90   # give DiSNet/MODNN max 90 s per graph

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
        plot_dir = PLOT_DIR / "variable_networks"
    plot_dir.mkdir(parents=True, exist_ok=True)

    # ── Load model (obs dim and action spec are topology-agnostic) ──
    # Use MAX_NODES so the checkpoint shape matches regardless of which
    # topology was used during training (train.py also uses MAX_NODES).
    from config import MAX_NODES as _MAX_NODES
    ref_env = SplitEnv(num_nodes=_MAX_NODES, use_offline_profiles=False, seed=seed)
    obs_d = ref_env.observation_space.shape[0]
    ac = ActorCritic(obs_d, ref_env.spec_action)
    ac.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True))
    ac = ac.to(device)
    ac.eval()

    print("=" * 80)
    print("  RL Agent – Variable-Topology Generalisation Evaluation")
    print(f"  Checkpoint: {ckpt_path}")
    print(f"  Phase 1: RL + DiSNet + MODNN on small TEST graphs  "
          f"({VARIABLE_TRAIN_SIZES}n, tag='test')")
    print(f"  Phase 2: RL only on large TEST graphs  "
          f"({VARIABLE_TEST_SIZES}n, tag='test')  [DiSNet/MODNN not applicable]")
    print("=" * 80)

    # ── Shared helper: evaluate one topology ──
    def _eval_one(net_path, *, run_baselines: bool):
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
        )

        rl_stats = evaluate_policy(ac, env, episodes=episodes, device=device)

        # RL latency: mean over all evaluated episodes (already computed by evaluate_policy)
        rl_lat_s = rl_stats["mean_latency"] / 1000.0

        disnet_lat_s = disnet_info = modnn_lat_s = modnn_info = None
        if run_baselines:
            with open(net_path, "rb") as f:
                G = _pickle.load(f)

            # DiSNet live (CPU — consistent with RL CPU-based latency estimation)
            try:
                res = _run_with_timeout(_run_disnet_on_graph, G,
                                        max_bandwidth=DISNET_BW_CAP,
                                        num_runs=1, device="cpu")
                disnet_lat_s = res["latency_s"]
                disnet_info  = (f"live ({res['num_nodes']}n, "
                                f"grps={len(res['execution_path'])}, "
                                f"dev/grp={res['num_devices_per_group']})")
            except (_TimeoutError, Exception) as exc:
                reason = "timeout >90s" if isinstance(exc, _TimeoutError) else str(exc)
                logger.warning("DiSNet failed on %s: %s",
                               net_name, reason)
                disnet_lat_s = None
                disnet_info  = f"FAILED: {reason}"

            # MODNN live (CPU — consistent with RL CPU-based latency estimation)
            try:
                res = _run_with_timeout(_run_modnn_on_graph, G,
                                        max_bandwidth=DISNET_BW_CAP,
                                        num_runs=1, device="cpu")
                modnn_lat_s = res["latency_s"]
                modnn_info  = (f"live ({res['num_devices']}d, "
                               f"nodes={res['device_nodes']})")
            except (_TimeoutError, Exception) as exc:
                reason = "timeout >90s" if isinstance(exc, _TimeoutError) else str(exc)
                logger.warning("MODNN failed on %s: %s",
                               net_name, reason)
                modnn_lat_s = None
                modnn_info  = f"FAILED: {reason}"

        return {
            "net_name":     net_name,
            "num_nodes":    num_nodes,
            "rl_lat_s":     rl_lat_s,
            "rl_lat_ms":    rl_lat_s * 1000.0,
            "disnet_lat_s": disnet_lat_s,
            "disnet_info":  disnet_info,
            "modnn_lat_s":  modnn_lat_s,
            "modnn_info":   modnn_info,
        }

    # ══════════════════════════════════════════════════════════════════════════
    # Phase 1 – Small test graphs (3/5/7/10n)  →  RL + DiSNet + MODNN
    # ══════════════════════════════════════════════════════════════════════════
    small_paths = get_variable_network_paths(
        VARIABLE_NETWORKS_DIR, sizes=VARIABLE_TRAIN_SIZES, split="train", tag="test"
    )
    if not small_paths:
        logger.warning(
            "No small test graphs found in %s (tag='test', sizes=%s). "
            "Run: python generate_variable_networks.py --tag test "
            "--sizes 3 4 5 6 7 8 9 10 --per-size 10 --seed 123",
            VARIABLE_NETWORKS_DIR, VARIABLE_TRAIN_SIZES,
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
        print(f"    RL Agent:  {rl:.4f} s  ({rec['rl_lat_ms']:.2f} ms)")
        print(f"    DiSNet:    {d_str}")
        print(f"    MODNN:     {m_str}")
        print(f"    vs DiSNet: {impr_d:+.1f}%  [{beat_d}]" if d is not None else f"    vs DiSNet: N/A  [FAILED]")
        print(f"    vs MODNN:  {impr_m:+.1f}%  [{beat_m}]" if m is not None else f"    vs MODNN:  N/A  [FAILED]")

        small_results[name] = rec
        sm_labels.append(f"{nn}n\n{name.split('_')[-1]}")
        sm_rl.append(rl)
        sm_d.append(d if d is not None else float("nan"))
        sm_m.append(m if m is not None else float("nan"))
        sm_splits.append("test")

    # ══════════════════════════════════════════════════════════════════════════
    # Phase 2 – Large test graphs (20n)  →  RL only
    # ══════════════════════════════════════════════════════════════════════════
    large_paths = get_variable_network_paths(
        VARIABLE_NETWORKS_DIR, sizes=VARIABLE_TEST_SIZES, split="test", tag="test"
    )
    if not large_paths:
        logger.warning(
            "No large test graphs found in %s (tag='test', sizes=%s). "
            "Run: python generate_variable_networks.py --tag test "
            "--sizes 20 --per-size 10 --seed 123",
            VARIABLE_NETWORKS_DIR, VARIABLE_TEST_SIZES,
        )

    print(f"\n{'─'*80}")
    print(f"  Phase 2 – Large test graphs  {VARIABLE_TEST_SIZES}n  –  "
          f"{len(large_paths)} graphs")
    print(f"  (DiSNet/MODNN omitted – select_path() is exponential on dense 20-node graphs)")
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
        print(f"    RL Agent:  {rl:.4f} s  ({rec['rl_lat_ms']:.2f} ms)")

        large_results[name] = rec
        lg_labels.append(f"{nn}n\n{name.split('_')[-1]}")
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
        for name, r in large_results.items():
            print(f"    {name}: RL={r['rl_lat_s']:.4f}s  "
                  f"(generalises to unseen {r['num_nodes']}-node topology)")

    print("=" * 80)

    # ── Plots ──
    if sm_rl:
        _plot_variable_comparison(
            sm_labels, sm_rl, sm_d, sm_m, sm_splits, plot_dir
        )
    if lg_rl:
        _plot_large_generalization(lg_labels, lg_rl, plot_dir)

    return {"small": small_results, "large": large_results}


def _plot_variable_comparison(
    labels, rl_lats, disnet_lats, modnn_lats, split_labels, save_dir: Path
):
    """Plot RL vs DiSNet / MODNN (inference) across variable-topology networks."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        logger.warning("matplotlib not available – skipping plots.")
        return

    # ── Aggregate by node count (mean per size) ──
    unique_sizes = sorted(set(int(lbl.split("n")[0]) for lbl in labels))
    agg_rl, agg_d, agg_m = [], [], []
    for n_s in unique_sizes:
        idxs = [i for i, lbl in enumerate(labels) if lbl.startswith(str(n_s) + "n")]
        agg_rl.append(np.mean([rl_lats[i]     for i in idxs]))
        agg_d.append( np.mean([disnet_lats[i] for i in idxs]))
        agg_m.append( np.mean([modnn_lats[i]  for i in idxs]))
    size_labels = [f"{n}n" for n in unique_sizes]

    x  = np.arange(len(unique_sizes))
    w  = 0.25
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    # ── Left: mean latency bar chart per node count ──
    ax = axes[0]
    ax.bar(x - w, agg_rl, w, label="RL Agent", color="#2196F3", edgecolor="k", lw=0.8)
    ax.bar(x,     agg_d,  w, label="DiSNet",   color="#4CAF50", edgecolor="k", lw=0.8)
    ax.bar(x + w, agg_m,  w, label="MODNN",    color="#FF9800", edgecolor="k", lw=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(size_labels, fontsize=11)
    ax.set_xlabel("Number of Nodes in Network", fontsize=12)
    ax.set_ylabel("Mean Inference Latency (s)", fontsize=12)
    ax.set_title("RL Agent vs DiSNet / MODNN\n(mean per node count)", fontsize=12)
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
    ax2.set_title("RL Agent Mean Improvement over DiSNet / MODNN\n(averaged per node count)", fontsize=12)
    ax2.legend(fontsize=10)
    ax2.grid(axis="y", alpha=0.3, linestyle="--")

    fig.suptitle("Variable-Topology Generalisation: RL vs DiSNet / MODNN (inference)",
                 fontsize=14, fontweight="bold")
    fig.tight_layout()

    path = save_dir / "variable_topology_comparison.png"
    fig.savefig(path, dpi=200, bbox_inches="tight")
    logger.info("  Saved → %s", path)
    plt.close(fig)

    # ── Second plot: scaling with node count ──
    unique_sizes = sorted(set(int(lbl.split("n")[0]) for lbl in labels))
    fig2, ax3 = plt.subplots(figsize=(10, 6))
    size_rl, size_d, size_m = {}, {}, {}
    for n_s in unique_sizes:
        idxs = [i for i, lbl in enumerate(labels) if lbl.startswith(str(n_s) + "n")]
        if idxs:
            size_rl[n_s] = np.mean([rl_lats[i] for i in idxs])
            size_d[n_s]  = np.mean([disnet_lats[i] for i in idxs])
            size_m[n_s]  = np.mean([modnn_lats[i] for i in idxs])

    xs = sorted(size_rl.keys())
    ax3.plot(xs, [size_rl[n] for n in xs], "o-", lw=2.5, ms=8,
             color="#2196F3", label="RL Agent (Ours)")
    ax3.plot(xs, [size_d[n]  for n in xs], "s--", lw=2.5, ms=8,
             color="#4CAF50", label="DiSNet ")
    ax3.plot(xs, [size_m[n]  for n in xs], "D--", lw=2.5, ms=8,
             color="#FF9800", label="MODNN ")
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
    """Bar chart of RL-agent latency on large (20-node) unseen test graphs."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        logger.warning("matplotlib not available – skipping large-graph plot.")
        return

    x = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(max(6, 2 * len(labels)), 5))
    ax.bar(x, rl_lats, color="#2196F3", edgecolor="k", lw=0.8,
           label="RL Agent (Ours)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=10)
    ax.set_xlabel("Number of Nodes in Network", fontsize=12)
    ax.set_ylabel("Inference Latency (s)", fontsize=12)
    ax.set_title("RL Generalisation to Unseen Large Topologies (20 nodes)",
                 fontsize=12)
    ax.legend(fontsize=10)
    ax.grid(axis="y", alpha=0.3, linestyle="--")
    ax.set_ylim(bottom=0)
    fig.tight_layout()

    path = save_dir / "large_generalization.png"
    fig.savefig(path, dpi=200, bbox_inches="tight")
    logger.info("  Saved → %s", path)
    plt.close(fig)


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
):
    set_seed(seed)

    _plot_dir = Path(plot_dir_str) if plot_dir_str else None

    if variable_networks:
        return main_variable_networks(
            model_path=model_path if model_path != str(BEST_MODEL_PATH)
                       else str(VARIABLE_NET_BEST_PATH),
            episodes=episodes,
            seed=seed,
            device=device,
            verbose=verbose,
            use_offline=use_offline,
            plot_dir=_plot_dir,
        )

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
    )
