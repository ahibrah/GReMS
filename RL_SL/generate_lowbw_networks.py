"""generate_lowbw_networks.py – Generate BA test networks with narrow low-BW links.

Purpose
-------
Bandwidth-controlled ablation experiment: reproduce DiSNet's design condition
(uniform ~15 Mbit/s links) to test whether RL still outperforms DiSNet/MODNN
when bandwidth heterogeneity is removed.

Generated networks are saved to  variable_networks_lowbw/  with tag 'test'
so evaluate.py --networks-dir can load them directly.

Usage
-----
    python generate_lowbw_networks.py                        # default settings
    python generate_lowbw_networks.py --bw-min 10 --bw-max 20
    python generate_lowbw_networks.py --bw-fixed 15          # exactly 15 Mbit/s on all links
"""

import argparse
import math
import pickle
import random
from pathlib import Path

import networkx as nx

# Mirror the same topology parameters as generate_variable_networks.py
BA_M              = 2
HUB_COMP_RANGE    = (5, 10)
WORKER_COMP_RANGE = (1, 6)

DEFAULT_SIZES    = [3, 4, 5, 6, 7, 8, 9, 10]
DEFAULT_PER_SIZE = 10     # 10 test graphs per size → 80 total
DEFAULT_SEED     = 999    # different seed from the main test set (seed=123)

OUTPUT_DIR = Path(__file__).resolve().parent / "variable_networks_lowbw"


def generate_lowbw_graph(
    n: int,
    bw_min: float,
    bw_max: float,
    bw_fixed: float = None,
    rng: random.Random = None,
) -> nx.Graph:
    """BA graph with n nodes; all edge BWs drawn uniformly from [bw_min, bw_max].

    If bw_fixed is set, every edge gets exactly that bandwidth (simulates the
    DiSNet paper's single-BW assumption).
    """
    if rng is None:
        rng = random

    m = min(BA_M, n - 1)
    ba_seed = rng.randint(0, 2**31)
    G_ba = nx.barabasi_albert_graph(n, m, seed=ba_seed)

    G = nx.Graph()
    G.add_nodes_from(range(n))
    G.add_edges_from(G_ba.edges())

    # Hub = highest-degree node → high compute
    degrees = dict(G.degree())
    hub = max(range(n), key=lambda i: (degrees[i], i))
    for i in range(n):
        rng_range = HUB_COMP_RANGE if i == hub else WORKER_COMP_RANGE
        G.nodes[i]["weight"] = rng.randint(*rng_range)

    # Bandwidth: fixed or uniform (NOT log-uniform – that's the whole point)
    for u, v in G.edges():
        if bw_fixed is not None:
            bw = int(bw_fixed)
        else:
            bw = int(rng.uniform(bw_min, bw_max))
            bw = max(bw, 1)
        G[u][v]["weight"] = bw

    assert nx.is_connected(G)
    return G


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--bw-min",   type=float, default=10.0,
                        help="Minimum link BW in Mbit/s (default 10)")
    parser.add_argument("--bw-max",   type=float, default=20.0,
                        help="Maximum link BW in Mbit/s (default 20)")
    parser.add_argument("--bw-fixed", type=float, default=None,
                        help="If set, every link gets exactly this BW (overrides min/max)")
    parser.add_argument("--sizes",    type=int, nargs="+", default=DEFAULT_SIZES)
    parser.add_argument("--per-size", type=int, default=DEFAULT_PER_SIZE)
    parser.add_argument("--seed",     type=int, default=DEFAULT_SEED)
    parser.add_argument("--out-dir",  type=str, default=str(OUTPUT_DIR))
    args = parser.parse_args()

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    rng = random.Random(args.seed)

    bw_desc = (f"fixed={args.bw_fixed} Mbit/s" if args.bw_fixed
               else f"uniform [{args.bw_min},{args.bw_max}] Mbit/s")
    print(f"Generating low-BW test networks  ({bw_desc})")
    print(f"  Sizes:    {args.sizes}")
    print(f"  Per size: {args.per_size}")
    print(f"  Seed:     {args.seed}")
    print(f"  Output:   {out}")
    print()

    total = 0
    for n in args.sizes:
        for idx in range(args.per_size):
            G = generate_lowbw_graph(
                n,
                bw_min=args.bw_min,
                bw_max=args.bw_max,
                bw_fixed=args.bw_fixed,
                rng=rng,
            )
            # Name matches the pattern expected by get_variable_network_paths:
            #   varnet_<n>nodes_<tag>_<idx>
            name = f"varnet_{n}nodes_test_{idx}"
            path = out / f"{name}.txt"
            with open(path, "wb") as f:
                f.write(pickle.dumps(G))

            bws = [d["weight"] for _, _, d in G.edges(data=True)]
            print(f"  Saved {name}  edges={G.number_of_edges()}  "
                  f"bw=[{min(bws)},{max(bws)}] Mbit/s")
            total += 1

    print(f"\nDone – {total} networks saved to {out}")


if __name__ == "__main__":
    main()
