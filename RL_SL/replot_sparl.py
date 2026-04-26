"""replot_sparl.py – Regenerate all SPARL evaluation plots from saved JSON files.

Iterates over all run/topology combinations and regenerates plots without
re-running any evaluation. Useful after plot-style changes.

Usage
-----
    # All K5 and K8 results (default):
    python replot_sparl.py

    # Single JSON file:
    python replot_sparl.py --json results/SPARL_K5_rgg_dynamic.json

    # Specific run IDs:
    python replot_sparl.py --runs K5 K8

    # Specific topologies:
    python replot_sparl.py --topologies rgg ba
"""

import argparse
import json
from pathlib import Path

from evaluate_SPARL import plot_sparl_results, plot_network_dynamics, plot_split_adaptation, _aggregate_by_size, _step_curves

RESULTS_DIR = Path(__file__).resolve().parent / "results"
PLOTS_DIR   = Path(__file__).resolve().parent / "plots"

DEFAULT_RUNS       = ["K5", "K8"]
DEFAULT_TOPOLOGIES = ["rgg", "ba", "ws", "er"]


def replot_one(json_path: Path, plot_dir: Path) -> None:
    print(f"  {json_path.name}  →  {plot_dir}")
    with open(json_path) as f:
        data = json.load(f)

    run_id          = data["run_id"]
    topology_tag    = data["topology_tag"]
    network_results = data["networks"]

    for rec in network_results.values():
        if "num_nodes" not in rec:
            rec["num_nodes"] = rec.get("sequences", [{}])[0].get("num_nodes", 0)

    size_summary = _aggregate_by_size(network_results)
    step_curves  = _step_curves(network_results)

    plot_sparl_results(
        size_summary=size_summary,
        step_curves=step_curves,
        network_results=network_results,
        plot_dir=plot_dir,
        run_id=run_id,
        topology_tag=topology_tag,
    )

    for net_name, rec in network_results.items():
        plot_network_dynamics(net_name, rec, plot_dir)
        plot_split_adaptation(net_name, rec, plot_dir)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--json", default=None,
                        help="Single JSON file to replot (overrides --runs/--topologies)")
    parser.add_argument("--plot-dir", default=None,
                        help="Output directory (only used with --json)")
    parser.add_argument("--runs", nargs="+", default=DEFAULT_RUNS,
                        help=f"Run IDs to process (default: {DEFAULT_RUNS})")
    parser.add_argument("--topologies", nargs="+", default=DEFAULT_TOPOLOGIES,
                        help=f"Topology families (default: {DEFAULT_TOPOLOGIES})")
    args = parser.parse_args()

    if args.json:
        json_path = Path(args.json)
        if args.plot_dir:
            plot_dir = Path(args.plot_dir)
        else:
            data = json.loads(json_path.read_text())
            plot_dir = PLOTS_DIR / f"eval_SPARL_{data['run_id']}_{data['topology_tag']}"
        replot_one(json_path, plot_dir)
        print("Done.")
        return

    missing = []
    found   = []
    for run in args.runs:
        for topo in args.topologies:
            json_path = RESULTS_DIR / f"SPARL_{run}_{topo}_dynamic.json"
            if json_path.exists():
                found.append((run, topo, json_path))
            else:
                missing.append(str(json_path))

    if missing:
        print("Warning — JSON files not yet available (eval still running?):")
        for p in missing:
            print(f"  {p}")

    if not found:
        print("No JSON files found. Nothing to do.")
        return

    print(f"Regenerating plots for {len(found)} result(s)...\n")
    for run, topo, json_path in found:
        plot_dir = PLOTS_DIR / f"eval_SPARL_{run}_{topo}"
        replot_one(json_path, plot_dir)

    print(f"\nAll done. {len(found)} result(s) replotted.")


if __name__ == "__main__":
    main()
