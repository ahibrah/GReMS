#!/usr/bin/env python3
"""
baseline_disnet.py – Compute correct DiSNet & MODNN baseline latencies
from the actual CSV experiment logs.

Reads the CSV files from logs/all_networks/ for each network (0–3) and
each method (DiSNet, MODNN).  Each CSV has 4 columns (no header):
  col 0: inference latency (seconds)
  col 1: energy
  col 2: reference metric (constant)
  col 3: accuracy (constant)

The script computes per-network averages and saves baselines.json.
"""

import csv
import json
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from utils import save_json, setup_logging

logger = setup_logging("baseline")

# ──────────────────────────────────────────────────
# Paths
# ──────────────────────────────────────────────────
_RL_SL_DIR = Path(__file__).resolve().parent
_PROJECT_ROOT = _RL_SL_DIR.parent
LOGS_ALL_NETWORKS = _PROJECT_ROOT / "logs" / "all_networks"
BASELINES_PATH = _RL_SL_DIR / "data" / "baselines.json"

NUM_NETWORKS = 4
METHODS = ["DiSNet", "MODNN"]


# ──────────────────────────────────────────────────
# CSV loading
# ──────────────────────────────────────────────────

def load_csv(path: Path) -> np.ndarray:
    """
    Load a CSV file (no header, comma-separated floats) into an ndarray.

    Returns shape (N, 4) array.
    """
    if not path.exists():
        raise FileNotFoundError(f"CSV not found: {path}")
    rows = []
    with open(path, "r") as f:
        reader = csv.reader(f)
        for row in reader:
            if row:
                rows.append([float(x) for x in row])
    return np.array(rows)


def get_csv_path(network_id: int, method: str) -> Path:
    """Return path to logs/all_networks/network{id}_{method}.csv."""
    return LOGS_ALL_NETWORKS / f"network{network_id}_{method}.csv"


# ──────────────────────────────────────────────────
# Latency computation from CSV data
# ──────────────────────────────────────────────────

def compute_latencies_from_csv(network_id: int, method: str) -> Dict:
    """
    Read the CSV for a given network/method and compute latency statistics.

    Returns a dict with per-run values and averages for all 4 columns.
    Column 0 = latency (s), column 1 = energy, column 2 = ref metric,
    column 3 = accuracy.
    """
    path = get_csv_path(network_id, method)
    data = load_csv(path)

    avg_latency = float(np.mean(data[:, 0]))
    avg_energy = float(np.mean(data[:, 1]))
    ref_metric = float(data[0, 2])   # constant across rows
    accuracy = float(data[0, 3])     # constant across rows

    return {
        "latency_s": round(avg_latency, 4),
        "latency_ms": round(avg_latency * 1000.0, 2),
        "energy_avg": round(avg_energy, 4),
        "ref_metric": round(ref_metric, 4),
        "accuracy": round(accuracy, 4),
        "num_runs": len(data),
        "latency_std_s": round(float(np.std(data[:, 0])), 4),
        "all_latencies_s": [round(float(x), 4) for x in data[:, 0]],
    }


def compute_all_baselines() -> Dict:
    """
    Compute DiSNet and MODNN latencies for all 4 networks.

    Returns a nested dict:
        results[network_id][method] = {latency_s, latency_ms, …}
    Also includes a "summary" key with per-method averages across networks.
    """
    results = {}

    for net_id in range(NUM_NETWORKS):
        net_key = f"network{net_id}"
        results[net_key] = {}

        for method in METHODS:
            path = get_csv_path(net_id, method)
            if not path.exists():
                logger.warning("Missing CSV: %s", path)
                continue

            stats = compute_latencies_from_csv(net_id, method)
            results[net_key][method] = stats
            logger.info(
                "Network %d  %7s │ latency = %.4f s  (%.2f ms)  "
                "energy = %.4f  accuracy = %.4f  [%d runs]",
                net_id, method,
                stats["latency_s"], stats["latency_ms"],
                stats["energy_avg"], stats["accuracy"],
                stats["num_runs"],
            )

    # ── Summary: per-method averages across all networks ──
    summary = {}
    for method in METHODS:
        latencies = []
        energies = []
        for net_id in range(NUM_NETWORKS):
            net_key = f"network{net_id}"
            if net_key in results and method in results[net_key]:
                latencies.append(results[net_key][method]["latency_s"])
                energies.append(results[net_key][method]["energy_avg"])
        if latencies:
            summary[method] = {
                "mean_latency_s": round(float(np.mean(latencies)), 4),
                "mean_latency_ms": round(float(np.mean(latencies)) * 1000.0, 2),
                "mean_energy": round(float(np.mean(energies)), 4),
                "per_network_latency_s": latencies,
            }

    results["summary"] = summary
    return results


# ──────────────────────────────────────────────────
# Convenience API for other modules
# ──────────────────────────────────────────────────

def get_disnet_baseline_latency(network_id: int) -> float:
    """Return the mean DiSNet latency (seconds) for a given network."""
    stats = compute_latencies_from_csv(network_id, "DiSNet")
    return stats["latency_s"]


def get_modnn_baseline_latency(network_id: int) -> float:
    """Return the mean MODNN latency (seconds) for a given network."""
    stats = compute_latencies_from_csv(network_id, "MODNN")
    return stats["latency_s"]


def get_baseline_latencies() -> Dict:
    """
    Return a dict with all baseline latencies (seconds) for quick comparison.

    Returns
    -------
    dict like::
        {
            0: {"DiSNet": 0.9992, "MODNN": 2.4409},
            1: {"DiSNet": 1.0251, "MODNN": 2.0470},
            ...
        }
    """
    result = {}
    for net_id in range(NUM_NETWORKS):
        result[net_id] = {}
        for method in METHODS:
            path = get_csv_path(net_id, method)
            if path.exists():
                stats = compute_latencies_from_csv(net_id, method)
                result[net_id][method] = stats["latency_s"]
    return result


# ──────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────

if __name__ == "__main__":
    print("=" * 72)
    print("  DiSNet & MODNN baseline latencies from CSV experiment logs")
    print("=" * 72)

    results = compute_all_baselines()

    # ── Per-network detail ──
    for net_id in range(NUM_NETWORKS):
        net_key = f"network{net_id}"
        if net_key not in results:
            continue
        print(f"\n=== Network {net_id} ===")
        for method in METHODS:
            if method not in results[net_key]:
                print(f"  {method}: (no data)")
                continue
            s = results[net_key][method]
            print(f"  {method:7s}: latency = {s['latency_s']:.4f} s  "
                  f"({s['latency_ms']:.2f} ms)  "
                  f"energy = {s['energy_avg']:.4f}  "
                  f"accuracy = {s['accuracy']:.4f}")

    # ── Summary ──
    print("\n" + "-" * 72)
    print("  Summary (average across all networks):")
    print("-" * 72)
    if "summary" in results:
        for method, info in results["summary"].items():
            print(f"  {method:7s}: mean latency = {info['mean_latency_s']:.4f} s  "
                  f"({info['mean_latency_ms']:.2f} ms)  "
                  f"mean energy = {info['mean_energy']:.4f}")
            print(f"           per-network: {info['per_network_latency_s']}")
    print("-" * 72)

    # ── Save ──
    # Remove large per-run arrays before saving (keep summary compact)
    save_results = {}
    for net_id in range(NUM_NETWORKS):
        net_key = f"network{net_id}"
        if net_key not in results:
            continue
        save_results[net_key] = {}
        for method in METHODS:
            if method not in results[net_key]:
                continue
            entry = dict(results[net_key][method])
            del entry["all_latencies_s"]  # too large for JSON summary
            save_results[net_key][method] = entry
    save_results["summary"] = results.get("summary", {})

    save_json(save_results, BASELINES_PATH)
    print(f"\nSaved to {BASELINES_PATH}")
