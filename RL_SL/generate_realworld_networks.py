"""generate_realworld_networks.py — Generate DiSNet-compatible graph files for
real-world backbone topologies (Abilene, NSFNET).

The topology structure (nodes, edges, geographic layout) is fixed and reflects
the actual network.  Node compute capacity and link bandwidth are sampled from
the same IoT distributions used during training, producing multiple instances
that test the agent under varied resource conditions while keeping the graph
structure constant.

Output directories
------------------
  variable_networks_abilene/  — 11-node Abilene backbone (Internet2, ~2003)
  variable_networks_nsfnet/   — 12-node NSFNET T3 backbone (~1992)

File naming follows the same convention as generate_variable_networks.py:
  varnet_11nodes_abilene_0.txt … varnet_11nodes_abilene_N.txt

Usage
-----
    python generate_realworld_networks.py
    python generate_realworld_networks.py --instances 20 --seed 42
    python generate_realworld_networks.py --plot-only   # re-plot without regenerating
"""

import argparse
import math
import pickle
import random
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np

# ── Output root ──
SCRIPT_DIR = Path(__file__).resolve().parent

# ── IoT feature distributions (same as generate_variable_networks.py) ──
BW_RANGE   = (5, 200)   # Mbit/s, log-uniform
COMP_RANGE = (1, 10)    # node compute weight, uniform int

# ─────────────────────────────────────────────────────────────────────
# Topology definitions
# ─────────────────────────────────────────────────────────────────────

# Abilene (Internet2) backbone — 11 nodes, 14 links
# Source: SNDlib dataset (sndlib.put.poznan.pl) + Bloem et al. (2007) Fig. 1.
# ATLAM5 (local Atlanta access node) merged into ATLA for a clean 11-node topology.
ABILENE_NODES = {
    0: "ATLA",   # Atlanta, GA
    1: "CHIN",   # Chicago, IL
    2: "DNVR",   # Denver, CO
    3: "HSTN",   # Houston, TX
    4: "IPLS",   # Indianapolis, IN
    5: "KSCY",   # Kansas City, MO
    6: "LOSA",   # Los Angeles, CA
    7: "NYCM",   # New York, NY
    8: "SNVA",   # Sunnyvale, CA
    9: "STTL",   # Seattle, WA
    10: "WASH",  # Washington DC
}
ABILENE_EDGES = [
    (0, 3),    # ATLA – HSTN
    (0, 4),    # ATLA – IPLS
    (0, 10),   # ATLA – WASH
    (1, 4),    # CHIN – IPLS
    (1, 7),    # CHIN – NYCM
    (2, 5),    # DNVR – KSCY
    (2, 8),    # DNVR – SNVA
    (2, 9),    # DNVR – STTL
    (3, 5),    # HSTN – KSCY
    (3, 6),    # HSTN – LOSA
    (4, 5),    # IPLS – KSCY
    (6, 8),    # LOSA – SNVA
    (7, 10),   # NYCM – WASH
    (8, 9),    # SNVA – STTL
]
# Geographic positions (normalised to [0,1]²)
ABILENE_POS = {
    0:  (0.75, 0.28),   # ATLA (Atlanta)
    1:  (0.65, 0.62),   # CHIN (Chicago)
    2:  (0.30, 0.55),   # DNVR (Denver)
    3:  (0.47, 0.18),   # HSTN (Houston)
    4:  (0.68, 0.50),   # IPLS (Indianapolis)
    5:  (0.50, 0.46),   # KSCY (Kansas City)
    6:  (0.10, 0.28),   # LOSA (Los Angeles)
    7:  (0.92, 0.65),   # NYCM (New York)
    8:  (0.08, 0.48),   # SNVA (Sunnyvale)
    9:  (0.08, 0.80),   # STTL (Seattle)
    10: (0.87, 0.52),   # WASH (Washington DC)
}

# NSFNET T3 backbone — 12 nodes, 15 links
# Source: widely used in networking research (~1992 topology).
# Node numbering matches the canonical diagram (Fig. 6.6 in the project docs):
#   0=San Diego, 1=Palo Alto, 2=Seattle, 3=Salt Lake/Boulder,
#   4=Urbana-Champaign, 5=Argonne, 6=Ann Arbor/Pittsburgh,
#   7=Princeton, 8=Ithaca/Cambridge, 9=College Park/Arlington,
#   10=Atlanta, 11=Houston.
# Edges (1,4) and (2,3) produce the characteristic X-crossing seen in the diagram.
NSFNET_NODES = {
    0:  "SAN",   # San Diego, CA
    1:  "PAL",   # Palo Alto / Moffett Field, CA
    2:  "SEA",   # Seattle, WA
    3:  "SLC",   # Salt Lake City / Boulder (UT/CO)
    4:  "CHM",   # Urbana-Champaign, IL
    5:  "ARG",   # Argonne, IL
    6:  "ANN",   # Ann Arbor / Pittsburgh (MI/PA)
    7:  "PRI",   # Princeton, NJ
    8:  "ITH",   # Ithaca / Cambridge (NY/MA)
    9:  "CPK",   # College Park / Arlington (MD/VA)
    10: "ATL",   # Atlanta, GA
    11: "HOU",   # Houston, TX
}
NSFNET_EDGES = [
    (0,  1),   # San Diego – Palo Alto
    (0, 11),   # San Diego – Houston
    (1,  2),   # Palo Alto – Seattle
    (1,  5),   # Palo Alto – Argonne
    (2,  3),   # Seattle – Salt Lake City       ─╯ X-crossing
    (3,  4),   # Salt Lake City – Urbana-Champaign
    (4,  5),   # Urbana-Champaign – Argonne
    (4, 11),   # Urbana-Champaign – Houston
    (5,  6),   # Argonne – Ann Arbor
    (6,  7),   # Ann Arbor – Princeton
    (7,  8),   # Princeton – Ithaca
    (7,  9),   # Princeton – College Park
    (8, 10),   # Ithaca – Atlanta
    (9, 10),   # College Park – Atlanta
    (10, 11),  # Atlanta – Houston
]
NSFNET_POS = {
    0:  (0.08, 0.18),   # San Diego
    1:  (0.07, 0.48),   # Palo Alto
    2:  (0.17, 0.83),   # Seattle
    3:  (0.28, 0.57),   # Salt Lake City
    4:  (0.52, 0.65),   # Urbana-Champaign
    5:  (0.50, 0.79),   # Argonne
    6:  (0.62, 0.73),   # Ann Arbor
    7:  (0.79, 0.73),   # Princeton
    8:  (0.88, 0.88),   # Ithaca
    9:  (0.68, 0.48),   # College Park
    10: (0.76, 0.28),   # Atlanta
    11: (0.51, 0.12),   # Houston
}

TOPOLOGIES = {
    "abilene": {
        "nodes": ABILENE_NODES,
        "edges": ABILENE_EDGES,
        "pos":   ABILENE_POS,
        "label": "Abilene (Internet2)",
    },
    "nsfnet": {
        "nodes": NSFNET_NODES,
        "edges": NSFNET_EDGES,
        "pos":   NSFNET_POS,
        "label": "NSFNET T3",
    },
}


# ─────────────────────────────────────────────────────────────────────
# Graph builder
# ─────────────────────────────────────────────────────────────────────

def _build_graph(topo_name: str, rng: random.Random) -> nx.Graph:
    """Return a NetworkX graph with fixed topology + random IoT features."""
    topo = TOPOLOGIES[topo_name]
    n = len(topo["nodes"])
    G = nx.Graph()

    for i in range(n):
        G.add_node(i, label=topo["nodes"][i])

    G.add_edges_from(topo["edges"])
    assert nx.is_connected(G), f"{topo_name} graph is disconnected — check edge list"

    # Node compute: uniform over COMP_RANGE — no designated hub.
    # DiSNet / MODNN / RL choose the split point at inference.
    comp_lo, comp_hi = COMP_RANGE
    for i in range(n):
        G.nodes[i]["weight"] = rng.randint(comp_lo, comp_hi)

    # Edge bandwidth: log-uniform over BW_RANGE (same as training)
    log_lo = math.log(BW_RANGE[0])
    log_hi = math.log(BW_RANGE[1])
    for u, v in G.edges():
        bw = int(math.exp(rng.uniform(log_lo, log_hi)))
        G[u][v]["weight"] = bw

    return G


# ─────────────────────────────────────────────────────────────────────
# Save / load helpers
# ─────────────────────────────────────────────────────────────────────

def _save(G: nx.Graph, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        f.write(pickle.dumps(G))


# ─────────────────────────────────────────────────────────────────────
# Plotting
# ─────────────────────────────────────────────────────────────────────

def _plot_topology(topo_name: str, G: nx.Graph, out_dir: Path, title_suffix: str = ""):
    """Plot a single topology instance with geographic layout and node labels."""
    topo = TOPOLOGIES[topo_name]
    pos  = topo["pos"]
    n    = G.number_of_nodes()

    import matplotlib.colors as mcolors
    degrees     = dict(G.degree())
    node_sizes  = [500 + 80 * degrees[i] for i in range(n)]

    comp_vals   = [G.nodes[i]["weight"] for i in range(n)]
    norm        = mcolors.Normalize(vmin=COMP_RANGE[0], vmax=COMP_RANGE[1])
    cmap        = plt.cm.RdYlBu_r
    node_colors = [cmap(norm(c)) for c in comp_vals]

    edge_bws    = [G[u][v]["weight"] for u, v in G.edges()]
    bw_min, bw_max = min(edge_bws), max(edge_bws)
    bw_norm     = [(b - bw_min) / max(bw_max - bw_min, 1) for b in edge_bws]
    edge_widths = [1.0 + 3.0 * w for w in bw_norm]
    edge_colors = [plt.cm.Blues(0.4 + 0.5 * w) for w in bw_norm]

    labels = {i: f"{topo['nodes'][i]}\n({G.nodes[i]['weight']})" for i in range(n)}

    fig, ax = plt.subplots(figsize=(9, 6))
    nx.draw_networkx_nodes(G, pos, ax=ax, node_color=node_colors,
                           node_size=node_sizes, alpha=0.9)
    nx.draw_networkx_edges(G, pos, ax=ax, width=edge_widths,
                           edge_color=edge_colors, alpha=0.8)
    nx.draw_networkx_labels(G, pos, labels=labels, ax=ax,
                            font_size=6, font_weight="bold", font_color="white")

    edge_bw_labels = {(u, v): f"{G[u][v]['weight']}" for u, v in G.edges()}
    nx.draw_networkx_edge_labels(G, pos, edge_labels=edge_bw_labels, ax=ax,
                                 font_size=5, label_pos=0.35)

    title = f"{topo['label']}  ({n} nodes, {G.number_of_edges()} links)"
    if title_suffix:
        title += f"  [{title_suffix}]"
    ax.set_title(title, fontsize=11)
    ax.axis("off")
    fig.tight_layout()

    out_dir.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        p = out_dir / f"topology_{topo_name}{('_' + title_suffix) if title_suffix else ''}.{ext}"
        fig.savefig(p, dpi=150, bbox_inches="tight")
        print(f"  Saved → {p}")
    plt.close(fig)


def _plot_all_instances(topo_name: str, graphs: list, out_dir: Path):
    """Grid plot showing all instances — same fixed topology, different IoT features."""
    topo    = TOPOLOGIES[topo_name]
    pos     = topo["pos"]
    n_inst  = len(graphs)
    ncols   = 5
    nrows   = math.ceil(n_inst / ncols)

    fig, axes = plt.subplots(nrows, ncols, figsize=(ncols * 4, nrows * 3.2))
    axes = np.array(axes).reshape(nrows, ncols)

    for idx, G in enumerate(graphs):
        ax  = axes[idx // ncols][idx % ncols]
        n   = G.number_of_nodes()
        import matplotlib.colors as mcolors
        degrees     = dict(G.degree())
        comp_vals   = [G.nodes[i]["weight"] for i in range(n)]
        norm        = mcolors.Normalize(vmin=COMP_RANGE[0], vmax=COMP_RANGE[1])
        node_colors = [plt.cm.RdYlBu_r(norm(c)) for c in comp_vals]
        node_sizes  = [300 + 50 * degrees[i] for i in range(n)]

        edge_bws   = [G[u][v]["weight"] for u, v in G.edges()]
        bw_min, bw_max = min(edge_bws), max(edge_bws)
        bw_norm    = [(b - bw_min) / max(bw_max - bw_min, 1) for b in edge_bws]
        edge_widths = [0.8 + 2.5 * w for w in bw_norm]
        edge_colors = [plt.cm.Blues(0.4 + 0.5 * w) for w in bw_norm]

        labels = {i: f"{topo['nodes'][i]}\n({G.nodes[i]['weight']})" for i in range(n)}

        nx.draw_networkx_nodes(G, pos, ax=ax, node_color=node_colors,
                               node_size=node_sizes, alpha=0.9)
        nx.draw_networkx_edges(G, pos, ax=ax, width=edge_widths,
                               edge_color=edge_colors, alpha=0.75)
        nx.draw_networkx_labels(G, pos, labels=labels, ax=ax,
                                font_size=5, font_weight="bold", font_color="white")
        edge_bw_labels = {(u, v): f"{G[u][v]['weight']}" for u, v in G.edges()}
        nx.draw_networkx_edge_labels(G, pos, edge_labels=edge_bw_labels, ax=ax,
                                     font_size=4, label_pos=0.35)
        ax.set_title(f"Instance {idx}", fontsize=8)
        ax.axis("off")

    # Hide unused axes
    for idx in range(n_inst, nrows * ncols):
        axes[idx // ncols][idx % ncols].axis("off")

    fig.suptitle(f"{topo['label']} — All {n_inst} instances  "
                 f"(fixed topology, varied IoT features)", fontsize=11, y=1.01)
    fig.tight_layout()

    out_dir.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        p = out_dir / f"all_instances_{topo_name}.{ext}"
        fig.savefig(p, dpi=150, bbox_inches="tight")
        print(f"  Saved → {p}")
    plt.close(fig)


def _plot_degree_distribution(topo_name: str, G: nx.Graph, out_dir: Path):
    """Bar chart of degree distribution for the fixed topology."""
    degrees = sorted(dict(G.degree()).values())
    topo    = TOPOLOGIES[topo_name]
    n       = G.number_of_nodes()

    fig, ax = plt.subplots(figsize=(5, 3))
    unique, counts = np.unique(degrees, return_counts=True)
    ax.bar(unique, counts, color="#1E88E5", edgecolor="white", alpha=0.85)
    ax.set_xlabel("Node degree")
    ax.set_ylabel("Count")
    ax.set_title(f"{topo['label']} — Degree distribution")
    ax.set_xticks(unique)
    fig.tight_layout()

    out_dir.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        p = out_dir / f"degree_dist_{topo_name}.{ext}"
        fig.savefig(p, dpi=150, bbox_inches="tight")
        print(f"  Saved → {p}")
    plt.close(fig)


# ─────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────

def generate(instances: int = 10, seed: int = 123, plot_only: bool = False):
    rng = random.Random(seed)

    for topo_name, topo in TOPOLOGIES.items():
        n        = len(topo["nodes"])
        out_dir  = SCRIPT_DIR / f"variable_networks_{topo_name}"
        plot_dir = SCRIPT_DIR / "plots" / f"topology_{topo_name}"

        print(f"\n{'='*60}")
        print(f"  {topo['label']}  ({n} nodes, {len(topo['edges'])} edges)")
        print(f"  Output: {out_dir}")
        print(f"{'='*60}")

        # Verify topology is connected
        G_check = nx.Graph()
        G_check.add_nodes_from(range(n))
        G_check.add_edges_from(topo["edges"])
        assert nx.is_connected(G_check), f"{topo_name} topology is disconnected!"
        print(f"  Connectivity: OK  |  avg degree: {2*len(topo['edges'])/n:.2f}")

        # Build all instances (re-use saved graphs for plot_only mode by loading them)
        all_graphs = []
        if not plot_only:
            for idx in range(instances):
                G    = _build_graph(topo_name, rng)
                name = f"varnet_{n}nodes_{topo_name}_{idx}"
                _save(G, out_dir / f"{name}.txt")
                all_graphs.append(G)
                if idx == 0:
                    hub0 = max(range(n), key=lambda i: dict(G.degree())[i])
                    print(f"  First instance hub: node {hub0}"
                          f"  compute={G.nodes[hub0]['weight']}")
            print(f"  Saved {instances} instances → {out_dir}/")
        else:
            # Load existing files for re-plotting
            for path in sorted(out_dir.glob(f"varnet_{n}nodes_{topo_name}_*.txt")):
                with open(path, "rb") as f:
                    all_graphs.append(pickle.loads(f.read()))

        # Representative single-graph plot (deterministic seed)
        G_rep = _build_graph(topo_name, random.Random(seed))
        _plot_topology(topo_name, G_rep, plot_dir)
        _plot_degree_distribution(topo_name, G_rep, plot_dir)

        # Grid plot of all instances
        if all_graphs:
            _plot_all_instances(topo_name, all_graphs, plot_dir)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Generate DiSNet graph files for Abilene and NSFNET topologies"
    )
    parser.add_argument("--instances", type=int, default=10,
                        help="Number of feature-randomised instances per topology (default: 10)")
    parser.add_argument("--seed", type=int, default=123,
                        help="Random seed for reproducibility (default: 123)")
    parser.add_argument("--plot-only", action="store_true",
                        help="Only regenerate plots without saving graph files")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    generate(instances=args.instances, seed=args.seed, plot_only=args.plot_only)
    print("\nDone. Run evaluate.py with --networks-dir variable_networks_abilene"
          " or --networks-dir variable_networks_nsfnet to evaluate.")
