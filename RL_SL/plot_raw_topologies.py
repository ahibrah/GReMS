"""
Plot the 4 real test graphs (BA, WS, RGG, ER) as-is, showing
compute capability (node weight) and bandwidth (edge weight).
"""
import os, sys, pickle
os.chdir(os.path.dirname(os.path.abspath(__file__)))

import matplotlib.pyplot as plt
import matplotlib.cm as cm
import matplotlib.colorbar as mcolorbar
import matplotlib.colors as mcolors
import networkx as nx
from pathlib import Path

OUT_DIR = Path("plots/topology_splitplans")
OUT_DIR.mkdir(parents=True, exist_ok=True)

TOPO_FILES = {
    "BA  (Barabási–Albert)":   "variable_networks/varnet_10nodes_0.txt",
    "WS  (Watts-Strogatz)":    "variable_networks_ws/varnet_10nodes_test_0.txt",
    "RGG (Random Geometric)":  "variable_networks_rgg/varnet_10nodes_rgg_0.txt",
    "ER  (Erdős–Rényi)":       "variable_networks_er/varnet_10nodes_er_0.txt",
}
SHORT = ["ba", "ws", "rgg", "er"]

fig, axes = plt.subplots(1, 4, figsize=(20, 5.5))
fig.suptitle("Real IoT Test Graphs — Compute Capability & Bandwidth",
             fontsize=14, fontweight="bold")

for ax, (title, path), short in zip(axes, TOPO_FILES.items(), SHORT):
    G = pickle.load(open(path, "rb"))
    pos = nx.spring_layout(G, seed=7)

    node_w  = dict(G.nodes(data="weight", default=1))
    edge_w  = {(u, v): G[u][v].get("weight", 1) for u, v in G.edges()}
    max_nw  = max(node_w.values())
    max_ew  = max(edge_w.values()) if edge_w else 1

    # Nodes: size + colour by compute weight
    norm_vals   = [node_w[n] / max_nw for n in G.nodes()]
    node_colors = [cm.YlOrRd(v) for v in norm_vals]
    node_sizes  = [350 + 900 * (node_w[n] / max_nw) for n in G.nodes()]

    # Edges: thickness by bandwidth
    edge_widths = [0.8 + 5.0 * (edge_w[(u, v)] / max_ew) for u, v in G.edges()]

    nx.draw_networkx_edges(G, pos, ax=ax, width=edge_widths,
                           edge_color="#888888", alpha=0.7)
    nx.draw_networkx_nodes(G, pos, ax=ax, node_color=node_colors,
                           node_size=node_sizes,
                           edgecolors="#333333", linewidths=1.4)

    # Node labels: id + compute value
    node_lbl = {n: f"n{n}\n(c={node_w[n]})" for n in G.nodes()}
    nx.draw_networkx_labels(G, pos, node_lbl, ax=ax,
                            font_size=7, font_color="#111111", font_weight="bold")

    # Edge labels: BW value
    edge_lbl = {(u, v): str(edge_w[(u, v)]) for u, v in G.edges()}
    nx.draw_networkx_edge_labels(G, pos, edge_lbl, ax=ax,
                                 font_size=5.5, font_color="#333333",
                                 bbox=dict(boxstyle="round,pad=0.1",
                                           fc="white", alpha=0.65, ec="none"))

    ax.set_title(title, fontsize=10, fontweight="bold", pad=8)
    ax.axis("off")

    # Colorbar for compute weight
    norm = mcolors.Normalize(vmin=1, vmax=max_nw)
    sm   = plt.cm.ScalarMappable(cmap=cm.YlOrRd, norm=norm)
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=ax, orientation="horizontal",
                        fraction=0.046, pad=0.04, aspect=20)
    cbar.set_label("Compute speed (c)", fontsize=7.5)
    cbar.ax.tick_params(labelsize=6.5)

fig.text(0.5, -0.01,
         "Node size & colour ∝ compute speed  |  Edge thickness ∝ bandwidth  "
         "|  Edge label = bandwidth value",
         ha="center", fontsize=9, style="italic", color="#555555")

plt.tight_layout()
for fmt in ["pdf", "png"]:
    out = OUT_DIR / f"raw_topologies.{fmt}"
    fig.savefig(out, dpi=180, bbox_inches="tight")
    print(f"Saved → {out}")
plt.close(fig)

# Individual files
for (title, path), short in zip(TOPO_FILES.items(), SHORT):
    G   = pickle.load(open(path, "rb"))
    pos = nx.spring_layout(G, seed=7)

    node_w  = dict(G.nodes(data="weight", default=1))
    edge_w  = {(u, v): G[u][v].get("weight", 1) for u, v in G.edges()}
    max_nw  = max(node_w.values())
    max_ew  = max(edge_w.values()) if edge_w else 1

    fig2, ax = plt.subplots(figsize=(6, 5.5))
    norm_vals   = [node_w[n] / max_nw for n in G.nodes()]
    node_colors = [cm.YlOrRd(v) for v in norm_vals]
    node_sizes  = [350 + 900 * (node_w[n] / max_nw) for n in G.nodes()]
    edge_widths = [0.8 + 5.0 * (edge_w[(u, v)] / max_ew) for u, v in G.edges()]

    nx.draw_networkx_edges(G, pos, ax=ax, width=edge_widths,
                           edge_color="#888888", alpha=0.7)
    nx.draw_networkx_nodes(G, pos, ax=ax, node_color=node_colors,
                           node_size=node_sizes,
                           edgecolors="#333333", linewidths=1.4)
    node_lbl = {n: f"n{n}\n(c={node_w[n]})" for n in G.nodes()}
    nx.draw_networkx_labels(G, pos, node_lbl, ax=ax,
                            font_size=8, font_color="#111111", font_weight="bold")
    edge_lbl = {(u, v): str(edge_w[(u, v)]) for u, v in G.edges()}
    nx.draw_networkx_edge_labels(G, pos, edge_lbl, ax=ax,
                                 font_size=6, font_color="#333333",
                                 bbox=dict(boxstyle="round,pad=0.1",
                                           fc="white", alpha=0.65, ec="none"))

    ax.set_title(title, fontsize=11, fontweight="bold", pad=8)
    ax.axis("off")

    norm = mcolors.Normalize(vmin=1, vmax=max_nw)
    sm   = plt.cm.ScalarMappable(cmap=cm.YlOrRd, norm=norm)
    sm.set_array([])
    cbar = fig2.colorbar(sm, ax=ax, orientation="horizontal",
                         fraction=0.046, pad=0.04, aspect=20)
    cbar.set_label("Compute speed (c)", fontsize=8)
    cbar.ax.tick_params(labelsize=7)

    fig2.tight_layout()
    for fmt in ["pdf", "png"]:
        out = OUT_DIR / f"raw_{short}.{fmt}"
        fig2.savefig(out, dpi=180, bbox_inches="tight")
        print(f"Saved → {out}")
    plt.close(fig2)

print("\nDone.")
