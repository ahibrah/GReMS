"""generate_variable_networks.py – Create random connected graphs for RL training/evaluation."""

import argparse
import math
import pickle
import random
from pathlib import Path

import networkx as nx

# ──────────────────────────────────────────────────────────────────
# Output directory  (RL_SL/variable_networks/)
# ──────────────────────────────────────────────────────────────────
NETWORKS_DIR = Path(__file__).resolve().parent / "variable_networks"
NETWORKS_DIR.mkdir(parents=True, exist_ok=True)

# ──────────────────────────────────────────────────────────────────
# Network generation parameters  (follow DiSNet conventions)
# ──────────────────────────────────────────────────────────────────
# Edge bandwidth in Mbit/s — log-uniform sampling over (BW_MIN, BW_MAX).
# Log-uniform gives equal probability mass per decade, covering:
#   5–15 Mbit/s  : congested WiFi / poor signal (IoT-realistic low end)
#  15–50 Mbit/s  : typical indoor IoT WiFi (DiSNet paper uses 15 Mbit/s)
#  50–200 Mbit/s : good WiFi / near-LAN conditions (Jetson Nano 802.11ac)
# Uniform sampling over (10, 200) put 15 Mbit/s in the bottom 3% of
# training samples; log-uniform puts it near the 20th percentile.
BW_RANGE = (5, 200)

# Node computational capacity (comp_rate = node weight in DiSNet).
# COMP_RANGE is the full range used for colormap normalisation.
# Hub and worker nodes are drawn from separate sub-ranges (see generator).
COMP_RANGE = (1, 10)
HUB_COMP_RANGE    = (5, 10)  # gateway / edge-server: higher compute capacity
WORKER_COMP_RANGE = (1, 6)   # IoT worker nodes: resource-constrained

# Default topology sizes and how many of each to generate
DEFAULT_SIZES = [3, 4, 5, 6, 7, 8, 9, 10, 20]
DEFAULT_PER_SIZE = 50         # 50 distinct random topologies per size

# Barabási-Albert attachment parameter m: each new node attaches to m
# existing nodes (chosen proportionally to degree).  m=2 produces
# hub-and-spoke-like scale-free graphs that resemble real IoT WiFi
# topologies where a few gateway nodes are highly connected.
# EDGE_DENSITY is kept for API compatibility but is no longer used;
# BA with m=2 yields ~3–3.5 average degree for n≥6 (realistic sparsity).
BA_M = 2
EDGE_DENSITY = 0.35  # superseded by BA_M; kept for backward compatibility


# ──────────────────────────────────────────────────────────────────
# Core graph generator  (mirrors network.py generate_random_graph)
# ──────────────────────────────────────────────────────────────────

def generate_random_connected_graph(
    n: int,
    bw_range: tuple = BW_RANGE,
    comp_range: tuple = COMP_RANGE,
    edge_density: float = EDGE_DENSITY,  # unused; kept for API compatibility
    rng: random.Random = None,
) -> nx.Graph:
    """Barabási-Albert IoT graph with n nodes.

    Topology
    --------
    Uses preferential attachment (BA model, m=min(2, n-1)) so that one or
    two nodes naturally accumulate high degree — mirroring a real IoT
    deployment where a gateway / edge server is the connectivity hub.

    Node compute
    ------------
    The highest-degree node (hub candidate) is assigned compute from
    HUB_COMP_RANGE (5–10); all other nodes from WORKER_COMP_RANGE (1–6).
    Ties in degree are broken by node index.

    Link bandwidth
    --------------
    Log-uniform sampling over bw_range so that low-BW conditions (5–15
    Mbit/s, typical congested IoT WiFi) receive proportional training
    coverage alongside good-WiFi / near-LAN conditions (50–200 Mbit/s).
    """
    if rng is None:
        rng = random

    # ── BA topology (connectivity guaranteed by construction) ──
    m = min(BA_M, n - 1)
    ba_seed = rng.randint(0, 2**31)
    G_ba = nx.barabasi_albert_graph(n, m, seed=ba_seed)

    G = nx.Graph()
    G.add_nodes_from(range(n))
    G.add_edges_from(G_ba.edges())

    # ── Hub node: highest degree → high compute (gateway role) ──
    degrees = dict(G.degree())
    hub_node = max(range(n), key=lambda i: (degrees[i], i))

    hub_lo,  hub_hi  = HUB_COMP_RANGE
    wkr_lo,  wkr_hi  = WORKER_COMP_RANGE
    for i in range(n):
        if i == hub_node:
            G.nodes[i]["weight"] = rng.randint(hub_lo, hub_hi)
        else:
            G.nodes[i]["weight"] = rng.randint(wkr_lo, wkr_hi)

    # ── Log-uniform BW: equal probability mass per decade ──
    log_lo = math.log(bw_range[0])
    log_hi = math.log(bw_range[1])
    for u, v in G.edges():
        bw = int(math.exp(rng.uniform(log_lo, log_hi)))
        G[u][v]["weight"] = bw

    assert nx.is_connected(G), "BA graph unexpectedly disconnected!"
    return G


# ──────────────────────────────────────────────────────────────────
# Save / Load helpers (pickle, same format as DiSNet network.py)
# ──────────────────────────────────────────────────────────────────

def save_variable_network(G: nx.Graph, name: str, directory: Path = NETWORKS_DIR) -> Path:
    """Save a NetworkX graph as a pickle to *directory/name*.txt."""
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{name}.txt"
    with open(path, "wb") as f:
        f.write(pickle.dumps(G))
    return path


def load_variable_network(name: str, directory: Path = NETWORKS_DIR) -> nx.Graph:
    """Load a previously saved variable network by name."""
    path = directory / f"{name}.txt"
    with open(path, "rb") as f:
        return pickle.loads(f.read())


def get_variable_network_paths(
    directory: Path = NETWORKS_DIR,
    sizes: list = None,
    split: str = "train",
    tag: str = None,
) -> list:
    """Return sorted Path list from *directory* filtered by sizes, split, and tag."""
    paths = sorted(directory.glob("*.txt"))
    result = []
    for p in paths:
        # Filename formats:
        #   no tag : varnet_<n>nodes_<idx>          (parts len 3)
        #   tagged : varnet_<n>nodes_<tag>_<idx>    (parts len 4+)
        try:
            parts = p.stem.split("_")
            n = int(parts[1].replace("nodes", ""))
        except (IndexError, ValueError):
            continue
        # Tag filter
        if tag is None:
            pass   # no filtering
        elif tag == "":
            # training files: 3rd segment must be numeric (no tag word)
            if len(parts) < 3 or not parts[2].isdigit():
                continue
        else:
            # tagged files: 3rd segment must equal the requested tag
            if len(parts) < 4 or parts[2] != tag:
                continue
        if sizes is not None and n not in sizes:
            continue
        if split == "train" and n > 10:
            continue
        if split == "test" and n < 20:
            continue
        result.append(p)
    return result


# ──────────────────────────────────────────────────────────────────
# Network summary
# ──────────────────────────────────────────────────────────────────

def describe_network(G: nx.Graph, name: str = "") -> str:
    bws = [d["weight"] for _, _, d in G.edges(data=True)]
    comps = [G.nodes[i]["weight"] for i in G.nodes()]
    return (
        f"{name}  nodes={G.number_of_nodes()}  edges={G.number_of_edges()}  "
        f"bw=[{min(bws)},{max(bws)}] Mbit/s  "
        f"comp=[{min(comps)},{max(comps)}]"
    )


# ──────────────────────────────────────────────────────────────────
# Topology visualisation
# ──────────────────────────────────────────────────────────────────

def plot_variable_networks(
    directory: Path = NETWORKS_DIR,
    out_dir: Path = None,
) -> None:
    """Draw every network as a graph (one PNG per node count) into out_dir."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import matplotlib.cm as cm
        import matplotlib.colors as mcolors
    except ImportError:
        print("matplotlib not available – skipping topology plots.")
        return

    if out_dir is None:
        out_dir = directory / "plots"
    out_dir.mkdir(parents=True, exist_ok=True)

    # ── Group files by node count ──
    all_paths = sorted(directory.glob("*.txt"))
    by_size: dict = {}
    for p in all_paths:
        try:
            n = int(p.stem.split("_")[1].replace("nodes", ""))
        except (IndexError, ValueError):
            continue
        by_size.setdefault(n, []).append(p)

    if not by_size:
        print(f"No networks found in {directory}")
        return

    norm = mcolors.Normalize(vmin=COMP_RANGE[0], vmax=COMP_RANGE[1])
    cmap = matplotlib.colormaps["RdYlBu_r"]

    for node_count, paths in sorted(by_size.items()):
        n_nets = len(paths)
        fig, axes = plt.subplots(1, n_nets, figsize=(5 * n_nets, 5),
                                 constrained_layout=True)
        if n_nets == 1:
            axes = [axes]

        is_test = node_count >= 20
        split_label = "UNSEEN TEST" if is_test else "TRAIN"
        split_color = "#B71C1C" if is_test else "#1B5E20"
        fig.suptitle(
            f"Variable Networks – {node_count} nodes   [{split_label}]",
            fontsize=14, fontweight="bold", color=split_color,
        )

        for ax, path in zip(axes, paths):
            with open(path, "rb") as f:
                G = pickle.loads(f.read())

            pos = nx.spring_layout(G, seed=42)

            # Node colours by comp-rate
            comp_vals = [G.nodes[i]["weight"] for i in G.nodes()]
            node_colors = [cmap(norm(c)) for c in comp_vals]

            nx.draw_networkx_nodes(G, pos, ax=ax, node_color=node_colors,
                                   node_size=600, alpha=0.9)
            nx.draw_networkx_edges(G, pos, ax=ax, edge_color="#555555",
                                   width=1.5, alpha=0.7)

            # Node labels: id + comp-rate
            node_labels = {i: f"{i}\n({G.nodes[i]['weight']})" for i in G.nodes()}
            nx.draw_networkx_labels(G, pos, labels=node_labels, ax=ax,
                                    font_size=8, font_weight="bold")

            # Edge labels: bandwidth
            edge_labels = {(u, v): f"{d['weight']}" for u, v, d in G.edges(data=True)}
            nx.draw_networkx_edge_labels(G, pos, edge_labels=edge_labels, ax=ax,
                                         font_size=7, alpha=0.85)

            ax.set_title(path.stem, fontsize=9)
            ax.axis("off")

        # constrained_layout handles spacing automatically
        for fmt in ("png",):
            out_path = out_dir / f"topology_{node_count}nodes.{fmt}"
            fig.savefig(out_path, dpi=180, bbox_inches="tight")
            print(f"  [plot] saved → {out_path}")
        plt.close(fig)

    print(f"\nTopology plots saved to {out_dir}/")


# ──────────────────────────────────────────────────────────────────
# Main generation loop
# ──────────────────────────────────────────────────────────────────

def generate_all(
    sizes: list = None,
    per_size: int = DEFAULT_PER_SIZE,
    seed: int = 42,
    directory: Path = NETWORKS_DIR,
    verbose: bool = True,
    plot: bool = True,
    tag: str = "",
) -> dict:
    """Generate per_size random graphs per node count; save as pickles. Returns name→graph dict."""
    if sizes is None:
        sizes = DEFAULT_SIZES

    master_rng = random.Random(seed)
    generated = {}

    tag_part = f"_{tag}" if tag else ""

    for n in sizes:
        for idx in range(per_size):
            name = f"varnet_{n}nodes{tag_part}_{idx}"
            child_seed = master_rng.randint(0, 2**31)
            child_rng = random.Random(child_seed)
            G = generate_random_connected_graph(n, rng=child_rng)
            path = save_variable_network(G, name, directory)
            generated[name] = G
            if verbose:
                print(f"  [saved] {describe_network(G, name)} → {path}")

    print(f"\nGenerated {len(generated)} networks in {directory}")

    # Auto-generate topology PDFs/PNGs (can be suppressed via plot=False)
    if plot:
        plot_variable_networks(directory=directory)

    return generated


# ──────────────────────────────────────────────────────────────────
# CLI
# ──────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Generate variable-topology networks for RL training/evaluation"
    )
    parser.add_argument(
        "--sizes", nargs="+", type=int, default=DEFAULT_SIZES,
        help="Node counts to generate (default: 3 5 7 10 20)",
    )
    parser.add_argument(
        "--per-size", type=int, default=DEFAULT_PER_SIZE,
        help="Number of distinct random topologies per size (default: 2)",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--tag", type=str, default="",
        help="Optional tag inserted in filename (e.g. 'test' → varnet_10nodes_test_0)",
    )
    parser.add_argument(
        "--out-dir", type=str, default=str(NETWORKS_DIR),
        help="Output directory for network files",
    )
    parser.add_argument(
        "--no-plots", action="store_true",
        help="Skip generating topology PDF/PNG visualisations",
    )
    args = parser.parse_args()

    print(f"Generating variable-topology networks …")
    print(f"  Sizes       : {args.sizes}")
    print(f"  Per size    : {args.per_size}")
    print(f"  Seed        : {args.seed}")
    print(f"  Output dir  : {args.out_dir}")
    print(f"  Plots       : {'disabled' if args.no_plots else 'enabled'}\n")

    nets = generate_all(
        sizes=args.sizes,
        per_size=args.per_size,
        seed=args.seed,
        tag=args.tag,
        directory=Path(args.out_dir),
        plot=not args.no_plots,
    )
