"""
profiling.py – Offline profiling utilities.

Loads DiSNet network topologies from the existing pickle files
(networks/network0.txt … network3.txt) and provides node/link/layer
profiles for the RL agent and baseline comparison.

Exports used by other modules:
  - load_layer_profiles, load_node_profiles, load_link_profiles
  - save_layer_profiles, save_node_profiles, save_link_profiles
  - profile_nodes, profile_links, profile_all_layers
  - generate_profiles_from_disnet_graph
  - load_disnet_network, get_all_disnet_networks, get_network_profiles
"""

import time
import pickle
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn

from config import (
    MODEL_CFG,
    NUM_LAYERS,
    NUM_NODES,
    LAYER_PROFILE_PATH,
    NODE_PROFILE_PATH,
    LINK_PROFILE_PATH,
    DEFAULT_COMP_POWERS,
    DEFAULT_TRANS_POWERS,
)
from utils import save_json, load_json, setup_logging

logger = setup_logging("profiling")

# ═══════════════════════════════════════════════════
# Project paths
# ═══════════════════════════════════════════════════
_RL_SL_DIR = Path(__file__).resolve().parent
_PROJECT_ROOT = _RL_SL_DIR.parent
NETWORKS_DIR = _PROJECT_ROOT / "networks"
LOGS_DIR = _PROJECT_ROOT / "logs" / "all_networks"


# ═══════════════════════════════════════════════════
# 1.  Layer profiling (compute time, memory, FLOPs)
# ═══════════════════════════════════════════════════

def _build_layer(cfg_tuple: tuple) -> nn.Module:
    """Instantiate a PyTorch layer from a DiSNet-style config tuple."""
    ltype = cfg_tuple[0]
    if ltype == "C":
        _, in_ch, out_ch, k, _, _ = cfg_tuple
        return nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=k, padding=k // 2),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(),
        )
    elif ltype == "M":
        _, _, _, k, _, _ = cfg_tuple
        return nn.MaxPool2d(kernel_size=k, stride=k)
    elif ltype == "D":
        _, size_in, size_out, _, _, _ = cfg_tuple
        return nn.Sequential(
            nn.Linear(size_in, size_out),
            nn.ReLU(),
        )
    else:
        raise ValueError(f"Unknown layer type: {ltype}")


def _dummy_input_for_layer(cfg_tuple: tuple, batch_size: int = 1) -> torch.Tensor:
    """Create a dummy input tensor matching the expected shape."""
    ltype = cfg_tuple[0]
    if ltype == "C":
        in_ch = cfg_tuple[1]
        out_ch = cfg_tuple[2]
        act_size = cfg_tuple[4]
        spatial = int(round((act_size / out_ch) ** 0.5))
        return torch.randn(batch_size, in_ch, spatial, spatial)
    elif ltype == "M":
        in_ch = cfg_tuple[1]
        k = cfg_tuple[3]
        out_ch = cfg_tuple[2]
        act_size = cfg_tuple[4]
        out_spatial = int(round((act_size / out_ch) ** 0.5))
        in_spatial = out_spatial * k
        return torch.randn(batch_size, in_ch, in_spatial, in_spatial)
    elif ltype == "D":
        size_in = cfg_tuple[1]
        return torch.randn(batch_size, size_in)
    else:
        raise ValueError(f"Unknown layer type: {ltype}")


def profile_layer_compute(
    cfg_tuple: tuple,
    device: torch.device = torch.device("cpu"),
    warmup: int = 5,
    repeats: int = 20,
) -> Dict[str, float]:
    """Time a single layer's forward pass and measure peak memory."""
    layer = _build_layer(cfg_tuple).to(device).eval()
    x = _dummy_input_for_layer(cfg_tuple).to(device)

    with torch.no_grad():
        for _ in range(warmup):
            _ = layer(x)

    if device.type == "cuda":
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats(device)

    times = []
    with torch.no_grad():
        for _ in range(repeats):
            t0 = time.perf_counter()
            _ = layer(x)
            if device.type == "cuda":
                torch.cuda.synchronize()
            t1 = time.perf_counter()
            times.append((t1 - t0) * 1000.0)

    peak_mem = 0
    if device.type == "cuda":
        peak_mem = torch.cuda.max_memory_allocated(device)

    # Parameter size (weights + biases) in bytes (float32)
    param_bytes = sum(p.numel() * 4 for p in layer.parameters())

    return {
        "forward_time_ms": float(np.median(times)),
        "peak_memory_bytes": int(peak_mem),
        "param_size_bytes": int(param_bytes),
        "flops": int(cfg_tuple[-1]),
        "activation_size": int(cfg_tuple[4]),
    }


def profile_all_layers(
    device: torch.device = torch.device("cpu"),
    warmup: int = 5,
    repeats: int = 20,
) -> List[Dict[str, Any]]:
    """Profile every layer defined in ``MODEL_CFG``."""
    results = []
    for idx, cfg in enumerate(MODEL_CFG):
        logger.info("Profiling layer %d / %d  (%s) …", idx + 1, NUM_LAYERS, cfg[0])
        info = profile_layer_compute(cfg, device=device, warmup=warmup, repeats=repeats)
        info["layer_index"] = idx
        info["layer_type"] = cfg[0]
        results.append(info)
    return results


# ═══════════════════════════════════════════════════
# 2.  Node profiling (simulated compute / memory)
# ═══════════════════════════════════════════════════

def profile_nodes(
    comp_powers: Optional[List[float]] = None,
    num_nodes: int = NUM_NODES,
) -> List[Dict[str, Any]]:
    """Build per-node capability profiles."""
    if comp_powers is None:
        comp_powers = DEFAULT_COMP_POWERS[:num_nodes]

    nodes = []
    for nid in range(num_nodes):
        nodes.append({
            "node_id": nid,
            "compute_capacity": float(comp_powers[nid % len(comp_powers)]),
            "available_memory_mb": float(np.random.uniform(256, 2048)),
            "current_load": float(np.random.uniform(0.0, 0.3)),
        })
    return nodes


# ═══════════════════════════════════════════════════
# 3.  Link profiling (bandwidth & latency)
# ═══════════════════════════════════════════════════

def profile_links(
    num_nodes: int = NUM_NODES,
    trans_powers: Optional[List[float]] = None,
    measure_real: bool = False,
) -> Dict[str, Any]:
    """Build pairwise link profiles (bandwidth in MB/s, latency in ms)."""
    if trans_powers is None:
        trans_powers = DEFAULT_TRANS_POWERS[:num_nodes]

    base_bw = 100.0
    bandwidth = np.zeros((num_nodes, num_nodes))
    latency = np.zeros((num_nodes, num_nodes))

    for i in range(num_nodes):
        for j in range(num_nodes):
            if i == j:
                bandwidth[i][j] = float("inf")
                latency[i][j] = 0.0
            else:
                scale = min(trans_powers[i % len(trans_powers)],
                            trans_powers[j % len(trans_powers)])
                bandwidth[i][j] = base_bw * scale * np.random.uniform(0.8, 1.2)
                latency[i][j] = np.random.uniform(0.5, 5.0)

    return {
        "bandwidth": bandwidth.tolist(),
        "latency": latency.tolist(),
    }


# ═══════════════════════════════════════════════════
# 4.  Save / Load helpers
# ═══════════════════════════════════════════════════

def save_layer_profiles(profiles: List[Dict], path: Path = LAYER_PROFILE_PATH) -> None:
    save_json(profiles, path)


def load_layer_profiles(path: Path = LAYER_PROFILE_PATH) -> List[Dict]:
    return load_json(path)


def save_node_profiles(profiles: List[Dict], path: Path = NODE_PROFILE_PATH) -> None:
    save_json(profiles, path)


def load_node_profiles(path: Path = NODE_PROFILE_PATH) -> List[Dict]:
    return load_json(path)


def save_link_profiles(profiles: Dict, path: Path = LINK_PROFILE_PATH) -> None:
    save_json(profiles, path)


def load_link_profiles(path: Path = LINK_PROFILE_PATH) -> Dict:
    return load_json(path)


# ═══════════════════════════════════════════════════
# 5.  DiSNet graph import  (load existing networks)
# ═══════════════════════════════════════════════════

def load_disnet_network(network_id: int) -> Any:
    """
    Load a DiSNet NetworkX graph from networks/network{id}.txt.

    Returns the NetworkX graph object.
    """
    path = NETWORKS_DIR / f"network{network_id}.txt"
    if not path.exists():
        raise FileNotFoundError(f"DiSNet network not found: {path}")
    with open(path, "rb") as f:
        G = pickle.loads(f.read())
    logger.info("Loaded DiSNet network %d: %d nodes, %d edges from %s",
                network_id, G.number_of_nodes(), G.number_of_edges(), path)
    return G


def generate_profiles_from_disnet_graph(
    graph_path: str,
    max_bandwidth_cap: Optional[float] = None,
    comm_pace_factor: float = 1.0,
) -> Tuple[List[Dict], Dict]:
    """
    Load a DiSNet NetworkX graph (pickle) and convert it to our profiling
    format so the RL agent trains on the exact same network topology.

    Parameters
    ----------
    graph_path : str or Path
        Path to the pickled NetworkX graph file.
    max_bandwidth_cap : float, optional
        If set, cap all bandwidths (in Mbit/s) to this value.
    comm_pace_factor : float, default 1.0
        Multiply converted bandwidths by this factor.

    Returns
    -------
    node_profiles : list[dict]
    link_profiles : dict  with ``bandwidth`` (MB/s) and ``latency`` (ms).
    """
    with open(graph_path, "rb") as f:
        G = pickle.loads(f.read())

    num_nodes = G.number_of_nodes()
    node_ids = sorted(G.nodes())

    # ── Node profiles ──
    node_profiles = []
    for nid in node_ids:
        node_profiles.append({
            "node_id": nid,
            "compute_capacity": float(G.nodes[nid]["weight"]),
            "available_memory_mb": 1024.0,
            "current_load": 0.0,
        })

    # ── Link profiles ──
    bw_NO_LINK = 0.01
    lat_NO_LINK = 50.0

    bandwidth = np.full((num_nodes, num_nodes), bw_NO_LINK)
    latency_mat = np.full((num_nodes, num_nodes), lat_NO_LINK)

    for i in range(num_nodes):
        bandwidth[i][i] = float("inf")
        latency_mat[i][i] = 0.0

    for u, v, data in G.edges(data=True):
        bw_mbit = float(data["weight"])
        if max_bandwidth_cap is not None:
            bw_mbit = min(bw_mbit, max_bandwidth_cap)
        bw_mbps = bw_mbit / 8.0 * comm_pace_factor

        bandwidth[u][v] = bw_mbps
        bandwidth[v][u] = bw_mbps
        latency_mat[u][v] = 0.5
        latency_mat[v][u] = 0.5

    link_profiles = {
        "bandwidth": bandwidth.tolist(),
        "latency": latency_mat.tolist(),
    }

    logger.info(
        "Loaded DiSNet graph: %d nodes, %d edges from %s",
        num_nodes, G.number_of_edges(), graph_path,
    )

    return node_profiles, link_profiles


def get_all_disnet_networks() -> Dict[int, Any]:
    """
    Load all available DiSNet networks (network0 … network3).

    Returns dict mapping network_id → NetworkX graph.
    """
    networks = {}
    for net_id in range(4):
        path = NETWORKS_DIR / f"network{net_id}.txt"
        if path.exists():
            networks[net_id] = load_disnet_network(net_id)
    return networks


def get_network_profiles(
    network_id: int,
    max_bandwidth_cap: Optional[float] = None,
    comm_pace_factor: float = 1.0,
) -> Tuple[List[Dict], Dict]:
    """
    Convenience: load a DiSNet network by ID and return
    (node_profiles, link_profiles).
    """
    path = NETWORKS_DIR / f"network{network_id}.txt"
    return generate_profiles_from_disnet_graph(
        str(path),
        max_bandwidth_cap=max_bandwidth_cap,
        comm_pace_factor=comm_pace_factor,
    )


# ═══════════════════════════════════════════════════
# 6.  One-shot: collect everything & save
# ═══════════════════════════════════════════════════

def collect_and_save_all(
    device: str = "cpu",
    num_nodes: int = NUM_NODES,
    measure_real_bw: bool = False,
) -> None:
    """Run full offline profiling and persist results."""
    logger.info("=== Starting offline profiling ===")

    dev = torch.device(device)
    layer_profiles = profile_all_layers(device=dev)
    save_layer_profiles(layer_profiles)

    node_profiles = profile_nodes(num_nodes=num_nodes)
    save_node_profiles(node_profiles)

    link_profiles = profile_links(num_nodes=num_nodes, measure_real=measure_real_bw)
    save_link_profiles(link_profiles)

    logger.info("=== Offline profiling complete ===")


# ──────────────────────────────────────────────────
# CLI entry-point
# ──────────────────────────────────────────────────
if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Offline profiling for split-inference")
    parser.add_argument("--device", type=str, default=None,
                        help="Profiling device (default: cuda if available, else cpu)")
    parser.add_argument("--skip-layer-profile", action="store_true",
                        help="Skip layer profiling (only print network info)")
    args = parser.parse_args()

    # Auto-detect device
    if args.device is None:
        dev = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        dev = args.device

    # Always show DiSNet networks
    print("Loading DiSNet networks …")
    nets = get_all_disnet_networks()
    for nid, G in nets.items():
        print(f"  Network {nid}: {G.number_of_nodes()} nodes, "
              f"{G.number_of_edges()} edges")

    # Profile and save fresh layer profiles
    if not args.skip_layer_profile:
        print(f"\nProfiling VGG-16 layers on {dev} …")
        dev_t = torch.device(dev)
        layer_profiles = profile_all_layers(device=dev_t)
        save_layer_profiles(layer_profiles)

        total_fwd = sum(lp["forward_time_ms"] for lp in layer_profiles)
        total_params = sum(lp["param_size_bytes"] for lp in layer_profiles)
        print(f"  Saved {len(layer_profiles)} layer profiles to {LAYER_PROFILE_PATH}")
        print(f"  Total forward time: {total_fwd:.2f} ms")
        print(f"  Total parameters: {total_params / 1e6:.1f} MB")
        for lp in layer_profiles:
            print(f"    Layer {lp['layer_index']:2d} ({lp['layer_type']}): "
                  f"fwd={lp['forward_time_ms']:.3f}ms  "
                  f"params={lp['param_size_bytes']/1e6:.2f}MB  "
                  f"act={lp['activation_size']*4/1e6:.2f}MB")
    else:
        print("\nSkipping layer profiling (--skip-layer-profile).")
        print(f"Using existing profiles from {LAYER_PROFILE_PATH}")
