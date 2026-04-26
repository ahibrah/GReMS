"""
Generate 4 topology figures (BA, WS, RGG, ER) using real test graphs,
running the G1 model to obtain actual split plans.

Layout per topology (3 panels):
  Left   : Raw network — nodes coloured/sized by compute weight, edges by BW,
           all values labelled.
  Centre : Split-plan graph — same layout, hub gold, nodes coloured by group.
  Right  : Assignment matrix — rows=groups, cols=nodes, filled=assigned.
"""
import os, sys, pickle
os.chdir(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ".")

import numpy as np
import torch
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.gridspec as gridspec
import networkx as nx
from pathlib import Path

from gnn_model import build_model
from environment import SplitEnv
from profiling import generate_profiles_from_disnet_graph
from action_space import decode_action
from config import MAX_NODES

OUT_DIR = Path("plots/topology_splitplans")
OUT_DIR.mkdir(parents=True, exist_ok=True)

CKPT   = "checkpoints/variable_networks_gnn_G1/varnet-gnn-G1-20260405-1613_best.pt"
DEVICE = "cpu"
SEED   = 42

# ── Group colour palette ──
GROUP_COLORS = ["#4C72B0", "#DD8452", "#55A868", "#C44E52", "#8172B2"]
HUB_COLOR    = "#F4C542"   # gold for hub
DEFAULT_NODE = "#AAAAAA"

TOPO_FILES = {
    "BA":  "variable_networks/varnet_10nodes_0.txt",
    "WS":  "variable_networks_ws/varnet_10nodes_test_0.txt",
    "RGG": "variable_networks_rgg/varnet_10nodes_rgg_0.txt",
    "ER":  "variable_networks_er/varnet_10nodes_er_0.txt",
}
TOPO_SUBTITLES = {
    "BA":  "Barabási–Albert  ·  scale-free, preferential attachment",
    "WS":  "Watts-Strogatz  ·  small-world, ring + shortcuts",
    "RGG": "Random Geometric Graph  ·  spatial proximity",
    "ER":  "Erdős-Rényi  ·  random graph",
}

# ── Load model ──
ref_env = SplitEnv(num_nodes=MAX_NODES, use_offline_profiles=False, seed=SEED)
raw     = torch.load(CKPT, map_location=DEVICE, weights_only=False)
sd      = raw["model"] if isinstance(raw, dict) and "model" in raw else raw
ac      = build_model(ref_env.observation_space.shape[0], ref_env.spec_action)
ac.load_state_dict(sd); ac.eval()
print("Loaded G1 checkpoint.")


def run_policy(path):
    node_profiles, link_profiles = generate_profiles_from_disnet_graph(
        path, max_bandwidth_cap=500.0)
    num_nodes = len(node_profiles)
    env = SplitEnv(num_nodes=num_nodes, max_chunks=num_nodes,
                   use_offline_profiles=False, seed=SEED,
                   inject_node_profiles=node_profiles,
                   inject_link_profiles=link_profiles,
                   use_bg_load=False)
    obs, _ = env.reset(seed=SEED)
    obs_t  = torch.tensor(obs, dtype=torch.float32).unsqueeze(0)
    with torch.no_grad():
        action, _, _ = ac.act(obs_t)
    decoded = decode_action(action.squeeze(0).cpu().numpy(), env.spec_action)
    return decoded, num_nodes


def layer_ranges(group_sizes, num_active):
    ranges, cursor = [], 1
    for g in range(num_active):
        sz = group_sizes[g]
        if sz == 0: break
        ranges.append(f"L{cursor}–L{cursor+sz-1}")
        cursor += sz
    return ranges


def draw_single_topo(fig, outer_gs, row, col, G, pos, decoded, num_nodes, name):
    """Fill a 2-row sub-grid: top=graph, bottom=assignment matrix."""
    inner = gridspec.GridSpecFromSubplotSpec(
        2, 1, subplot_spec=outer_gs[row, col],
        height_ratios=[3, 1.4], hspace=0.35)
    ax_g   = fig.add_subplot(inner[0])   # network graph
    ax_mat = fig.add_subplot(inner[1])   # assignment matrix

    num_active  = decoded["num_active_groups"]
    group_sizes = decoded["group_sizes"]
    assignment  = decoded["assignment"]
    hub_node    = decoded["hub_node"]
    chunks      = decoded["chunks"]
    lr          = layer_ranges(group_sizes, num_active)

    # ── Build assignment matrix: shape (num_active, num_nodes) ──
    mat = np.zeros((num_active, num_nodes), dtype=int)
    for g in range(num_active):
        for nid in assignment[g]:
            if nid < num_nodes:
                mat[g, nid] = 1

    # ── Colour each node by the group(s) it appears in ──
    # If a node is in multiple groups → use the last group's colour
    # Hub (in all groups usually) → gold
    node_colors = []
    for n in G.nodes():
        if n == hub_node:
            node_colors.append(HUB_COLOR)
        else:
            grps = [g for g in range(num_active) if mat[g, n] == 1]
            if grps:
                node_colors.append(GROUP_COLORS[grps[-1] % len(GROUP_COLORS)])
            else:
                node_colors.append(DEFAULT_NODE)

    node_weights  = dict(G.nodes(data="weight", default=1))
    max_nw        = max(node_weights.values())
    node_sizes    = [400 + 700 * (node_weights[n] / max_nw) for n in G.nodes()]

    edge_weights  = [G[u][v].get("weight", 1) for u, v in G.edges()]
    max_ew        = max(edge_weights) if edge_weights else 1
    edge_widths   = [0.5 + 3.5 * (w / max_ew) for w in edge_weights]
    hub_borders   = ["#222222" if n == hub_node else "#555555" for n in G.nodes()]
    lw_borders    = [3.0 if n == hub_node else 1.0 for n in G.nodes()]

    nx.draw_networkx_edges(G, pos, ax=ax_g, width=edge_widths,
                           edge_color="#CCCCCC", alpha=0.85)
    nx.draw_networkx_nodes(G, pos, ax=ax_g, node_color=node_colors,
                           node_size=node_sizes,
                           edgecolors=hub_borders, linewidths=lw_borders)
    labels = {n: f"n{n}★" if n == hub_node else f"n{n}" for n in G.nodes()}
    nx.draw_networkx_labels(G, pos, labels, ax=ax_g,
                            font_size=7.5, font_color="#111111", font_weight="bold")
    ax_g.set_title(f"{name}  —  {TOPO_SUBTITLES[name]}", fontsize=9.5,
                   fontweight="bold", pad=6)
    ax_g.axis("off")

    # Mini legend inside graph panel
    patches = ([mpatches.Patch(color=HUB_COLOR, label=f"Hub  n{hub_node} ★")] +
               [mpatches.Patch(color=GROUP_COLORS[g % len(GROUP_COLORS)],
                               label=f"G{g+1}  {lr[g] if g<len(lr) else ''}  ×{chunks[g]}ch")
                for g in range(num_active)])
    ax_g.legend(handles=patches, fontsize=6.5, loc="upper right",
                framealpha=0.88, ncol=1)

    # ── Assignment matrix (heatmap) ──
    # Rows = groups (top=G1), columns = nodes (n0..n9)
    cmap_list = [HUB_COLOR if n == hub_node else "#DDDDDD" for n in range(num_nodes)]

    for g in range(num_active):
        for n in range(num_nodes):
            color = GROUP_COLORS[g % len(GROUP_COLORS)] if mat[g, n] else "#F5F5F5"
            rect  = plt.Rectangle([n - 0.45, num_active - g - 1.45],
                                  0.9, 0.9,
                                  facecolor=color, edgecolor="#BBBBBB", linewidth=0.6)
            ax_mat.add_patch(rect)
            if mat[g, n]:
                ch_str = f"×{chunks[g]}" if chunks[g] > 1 else ""
                ax_mat.text(n, num_active - g - 1,
                            ch_str, ha="center", va="center",
                            fontsize=6, color="white", fontweight="bold")

    # Row labels (groups)
    for g in range(num_active):
        lbl = f"G{g+1}  {lr[g] if g<len(lr) else ''}"
        ax_mat.text(-0.7, num_active - g - 1, lbl,
                    ha="right", va="center", fontsize=7, color="#333333")

    # Column labels (nodes)
    for n in range(num_nodes):
        star = "★" if n == hub_node else ""
        ax_mat.text(n, num_active + 0.05, f"n{n}{star}",
                    ha="center", va="bottom", fontsize=7,
                    color="#333333", fontweight="bold" if n == hub_node else "normal")

    ax_mat.set_xlim(-1.2, num_nodes - 0.4)
    ax_mat.set_ylim(-0.6, num_active + 0.5)
    ax_mat.set_title("Node assignment per pipeline group  (×N = parallel chunks)",
                     fontsize=7.5, pad=3, color="#444444")
    ax_mat.axis("off")


# ── Run policy on all topologies ──
results = {}
for name, path in TOPO_FILES.items():
    print(f"Running G1 on {name} …")
    decoded, num_nodes = run_policy(path)
    G   = pickle.load(open(path, "rb"))
    pos = nx.spring_layout(G, seed=7)
    results[name] = (G, pos, decoded, num_nodes)
    lr = layer_ranges(decoded["group_sizes"], decoded["num_active_groups"])
    print(f"  groups={decoded['num_active_groups']}  hub=n{decoded['hub_node']}  "
          f"chunks={decoded['chunks'][:decoded['num_active_groups']]}  layers={lr}")

# ── 2×2 combined figure ──
fig = plt.figure(figsize=(16, 14))
fig.suptitle("G1 Agent — Actual Split Inference Decisions on Real Test Graphs",
             fontsize=14, fontweight="bold", y=1.005)
outer = gridspec.GridSpec(2, 2, figure=fig, hspace=0.55, wspace=0.30)

for idx, (name, (G, pos, decoded, num_nodes)) in enumerate(results.items()):
    draw_single_topo(fig, outer, idx // 2, idx % 2,
                     G, pos, decoded, num_nodes, name)

fig.text(0.5, -0.005,
         "Coloured block = node is assigned to that group  |  "
         "×N = N parallel chunks  |  Hub ★ = central aggregation node  |  "
         "Node size ∝ compute speed,  edge thickness ∝ bandwidth",
         ha="center", fontsize=9, style="italic", color="#555555")

for fmt in ["pdf", "png"]:
    out = OUT_DIR / f"topology_splitplans.{fmt}"
    fig.savefig(out, dpi=180, bbox_inches="tight")
    print(f"Saved → {out}")
plt.close(fig)

# ── Individual figures ──
for name, (G, pos, decoded, num_nodes) in results.items():
    fig2 = plt.figure(figsize=(7, 7.5))
    gs2  = gridspec.GridSpec(1, 1, figure=fig2)
    draw_single_topo(fig2, gs2, 0, 0, G, pos, decoded, num_nodes, name)
    fig2.tight_layout()
    for fmt in ["pdf", "png"]:
        out = OUT_DIR / f"topo_{name.lower()}.{fmt}"
        fig2.savefig(out, dpi=180, bbox_inches="tight")
        print(f"Saved → {out}")
    plt.close(fig2)

print("\nAll done.")
