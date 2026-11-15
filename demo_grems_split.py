"""
Presentation demo for the GReMS split-inference agent.
Runs dynamic MMPP + G-E sequences on 5-node RGG networks and saves one PNG
per sequence showing the agent's evolving split decisions over NUM_STEPS steps.
"""

import os
import sys
import pickle
import random
from dataclasses import replace as dc_replace
from pathlib import Path

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import torch
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

os.chdir(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ".")

from action_space import decode_action
from config import DISNET_BW_CAP, MAX_NODES, SEED
from environment import SplitEnv
from gnn_model import build_model
from profiling import generate_profiles_from_disnet_graph
from utils import set_seed

# ── Demo parameters ───────────────────────────────────────────────────────────
CKPT_PATH    = Path("checkpoints/checkpoints/variable_networks_GReMS_FINAL/grems_final.pt")
RGG_DIR      = Path("variable_networks_rgg")
OUT_DIR      = Path("plots/demo_grems_sequences_final_4")
DEVICE       = "cpu"
NUM_SEQS     = 10    # sequences per network
NUM_STEPS    = 5     # MMPP+G-E steps per sequence
NUM_NETWORKS = 3     # 3 different RGG networks
RGG_PREFIX   = "varnet_5nodes_rgg_"   # 5-node RGG networks
RAND_SEED    = 29    # fixed so reruns select the same networks (seed 29: rgg_40, rgg_12, rgg_29)

HUB_COLOR = "#F4C542"


def _bw_color(factor: float) -> str:
    # G-E BAD state: 0.30-0.50x base BW; GOOD state: 0.80-1.00x.
    # 0.65 sits in the gap between the two states.
    return "#00CC44" if factor > 0.65 else "#D62728"


def layer_ranges(group_sizes: list, num_active: int) -> list:
    ranges, cursor = [], 1
    for g in range(num_active):
        sz = group_sizes[g]
        if sz == 0:
            break
        end = cursor + sz - 1
        ranges.append(f"L{cursor}-{end}")
        cursor += sz
    return ranges


def draw_step_panel(
    ax_g: plt.Axes,
    ax_mat: plt.Axes,
    G: nx.Graph,
    pos: dict,
    decoded: dict,
    node_profiles: list,
    link_bw: np.ndarray,
    base_bw: np.ndarray,
    num_nodes: int,
) -> None:
    num_active  = decoded["num_active_groups"]
    group_sizes = decoded["group_sizes"]
    assignment  = decoded["assignment"]
    hub_node    = decoded["hub_node"]
    lr          = layer_ranges(group_sizes, num_active)

    mat = np.zeros((num_active, num_nodes), dtype=int)
    for g in range(num_active):
        for nid in assignment[g]:
            if nid < num_nodes:
                mat[g, nid] = 1

    loads       = [float(p.get("current_load", 0.0)) for p in node_profiles]
    caps        = [float(p.get("compute_capacity", 1.0)) for p in node_profiles]
    max_cap     = max(caps) if caps else 1.0
    node_sizes  = [1800 + 2400 * (c / max_cap) for c in caps]
    node_colors = [HUB_COLOR if n == hub_node else "#CCCCCC" for n in G.nodes()]
    edge_colors = [_bw_color(link_bw[u, v] / max(base_bw[u, v], 1e-6)) for u, v in G.edges()]

    nx.draw_networkx_edges(G, pos, ax=ax_g, width=3.0,
                           edge_color=edge_colors, alpha=0.9)
    nx.draw_networkx_nodes(G, pos, ax=ax_g, node_color=node_colors,
                           node_size=node_sizes, edgecolors="#333333", linewidths=2.0)
    labels = {n: (f"n{n}*" if n == hub_node else f"n{n}") for n in G.nodes()}
    nx.draw_networkx_labels(G, pos, labels, ax=ax_g,
                            font_size=24, font_weight="bold", font_color="#111111")

    for n, (x, y) in pos.items():
        ax_g.annotate(
            f"{loads[n] * 100:.0f}% load",
            xy=(x, y), xytext=(0, -38), textcoords="offset points",
            ha="center", va="top", fontsize=20, color="#222222", fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.8),
        )
    ax_g.axis("off")

    for g in range(num_active):
        for n in range(num_nodes):
            ax_mat.add_patch(plt.Rectangle(
                [n - 0.45, num_active - g - 1.45], 0.9, 0.9,
                facecolor="#333333" if mat[g, n] else "#F8F8F8",
                edgecolor="#888888", linewidth=0.8,
            ))

    for g in range(num_active):
        lbl = f"G{g + 1}  {lr[g] if g < len(lr) else ''}  (x{int(mat[g].sum())})"
        ax_mat.text(-0.7, num_active - g - 1, lbl,
                    ha="right", va="center", fontsize=23,
                    color="#222222", fontweight="bold")

    for n in range(num_nodes):
        star = "*" if n == hub_node else ""
        ax_mat.text(n, num_active + 0.15, f"n{n}{star}",
                    ha="center", va="bottom", fontsize=23,
                    fontweight="bold" if n == hub_node else "normal", color="#222222")

    ax_mat.set_xlim(-3.2, num_nodes - 0.3)
    ax_mat.set_ylim(-0.6, num_active + 0.9)
    ax_mat.axis("off")


# ─────────────────────────────────────────────────────────────────────────────
# Main demo routine
# ─────────────────────────────────────────────────────────────────────────────

def run_demo() -> None:
    set_seed(RAND_SEED)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    print(f"RAND_SEED={RAND_SEED}")
    print(f"Loading checkpoint: {CKPT_PATH}")
    if not CKPT_PATH.exists():
        raise FileNotFoundError(f"Checkpoint not found: {CKPT_PATH}")

    ref_env  = SplitEnv(num_nodes=MAX_NODES, use_offline_profiles=False, seed=RAND_SEED)
    obs_dim  = ref_env.observation_space.shape[0]
    raw_ckpt = torch.load(CKPT_PATH, map_location=DEVICE, weights_only=False)
    sd       = raw_ckpt["model"] if isinstance(raw_ckpt, dict) and "model" in raw_ckpt else raw_ckpt
    ac       = build_model(obs_dim, ref_env.spec_action)
    ac.load_state_dict(sd)
    ac = ac.to(DEVICE)
    ac.eval()
    print(f"  obs_dim={obs_dim}   params={sum(p.numel() for p in ac.parameters() if p.requires_grad):,}")

    rgg_files = sorted(RGG_DIR.glob(f"{RGG_PREFIX}*.txt"))
    if not rgg_files:
        raise FileNotFoundError(f"No RGG networks found in {RGG_DIR} with prefix '{RGG_PREFIX}'")
    rng      = random.Random(RAND_SEED)
    selected = rng.sample(rgg_files, min(NUM_NETWORKS, len(rgg_files)))
    print(f"Selected networks: {[f.stem for f in selected]}\n")

    for net_path in selected:
        print(f"== {net_path.stem} ==")

        node_profiles_base, link_profiles_base = generate_profiles_from_disnet_graph(
            str(net_path), max_bandwidth_cap=DISNET_BW_CAP,
        )
        num_nodes = len(node_profiles_base)
        base_bw   = np.array(link_profiles_base["bandwidth"], dtype=float)

        with open(net_path, "rb") as fh:
            G_orig = pickle.load(fh)
        G_topo = nx.Graph()
        G_topo.add_nodes_from(range(num_nodes))
        G_topo.add_edges_from(G_orig.edges())
        pos = nx.spring_layout(G_topo, seed=RAND_SEED)

        env = SplitEnv(
            num_nodes=num_nodes,
            max_chunks=num_nodes,
            use_offline_profiles=False,
            seed=RAND_SEED,
            inject_node_profiles=node_profiles_base,
            inject_link_profiles=link_profiles_base,
            use_bg_load=True,
        )
        decode_spec = dc_replace(env.spec_action, num_nodes=num_nodes)

        for seq_idx in range(NUM_SEQS):
            # Reset G-E chain to all-GOOD so every sequence starts fresh.
            env._link_bw_initialized = False
            obs, _ = env.reset()
            step_records = []

            for _ in range(NUM_STEPS):
                cur_node_profiles = [dict(p) for p in env.node_profiles]
                cur_link_bw       = np.array(env.link_profiles["bandwidth"], dtype=float)

                with torch.no_grad():
                    action, _, _ = ac.act(
                        torch.as_tensor(obs, dtype=torch.float32, device=DEVICE),
                        deterministic=True,
                    )
                action_np = action.cpu().numpy()

                decoded        = decode_action(action_np, decode_spec,
                                               adjacency=env._base_adjacency)
                _, _, _, _, info = env.step(action_np)

                step_records.append({
                    "decoded":           decoded,
                    "latency_ms":        info["latency_ms"],
                    "num_active_groups": info["num_active_groups"],
                    "node_profiles":     cur_node_profiles,
                    "link_bw":           cur_link_bw,
                })
                obs = env.advance_dynamics()

            fig, axes = plt.subplots(
                2, NUM_STEPS,
                figsize=(NUM_STEPS * 7.5, 15),
                gridspec_kw={"height_ratios": [2.8, 1.8]},
            )
            if NUM_STEPS == 1:
                axes = np.array(axes).reshape(2, 1)

            for t, rec in enumerate(step_records):
                dec        = rec["decoded"]
                num_active = dec["num_active_groups"]
                sigma_v    = tuple(dec["group_sizes"][:num_active])
                sigma_h    = tuple(
                    len(set(nid for nid in dec["assignment"][g] if nid < num_nodes))
                    for g in range(num_active)
                )
                hub    = dec["hub_node"]
                sv_str = "(" + ", ".join(str(v) for v in sigma_v) + ")"
                sh_str = "(" + ", ".join(str(v) for v in sigma_h) + ")"
                axes[0][t].set_title(
                    f"Step {t + 1}   |   {rec['latency_ms']:.0f} ms\n"
                    f"$a_t = ({num_active},\\ {sv_str},\\ {sh_str},"
                    f"\\ \\mathrm{{n{hub}}},\\ \\mathcal{{W}})$",
                    fontsize=24, pad=14,
                )
                draw_step_panel(
                    axes[0][t], axes[1][t],
                    G_topo, pos,
                    rec["decoded"],
                    rec["node_profiles"],
                    rec["link_bw"],
                    base_bw,
                    num_nodes,
                )

            plt.tight_layout()

            legend_handles = [
                Patch(facecolor="#333333", edgecolor="#888888",
                      label="Device works in this stage"),
                Patch(facecolor="#F8F8F8", edgecolor="#888888",
                      label="Device not assigned work in this stage"),
                Patch(facecolor=HUB_COLOR, edgecolor="#333333",
                      label="Hub device (n*)"),
                Line2D([0], [0], color="#00CC44", linewidth=5,
                       label="Link with good bandwidth"),
                Line2D([0], [0], color="#D62728", linewidth=5,
                       label="Link with degraded bandwidth"),
            ]
            fig.legend(handles=legend_handles, loc="lower center",
                       bbox_to_anchor=(0.5, -0.07), ncol=3, frameon=False,
                       fontsize=24, handlelength=1.8, handleheight=1.6,
                       columnspacing=2.5)

            mean_lat = float(np.mean([r["latency_ms"] for r in step_records]))
            out_path = OUT_DIR / f"{net_path.stem}_seq{seq_idx + 1:02d}.png"
            fig.savefig(out_path, dpi=110, bbox_inches="tight")
            plt.close(fig)
            print(f"  Seq {seq_idx + 1:2d}  mean_lat={mean_lat:.1f} ms  ->  {out_path.name}")

        print()

    print(f"All done.  PNGs saved to: {OUT_DIR}/")


if __name__ == "__main__":
    run_demo()
