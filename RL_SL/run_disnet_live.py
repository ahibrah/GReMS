"""
run_disnet_live.py – Run DiSNet's actual inference on a given network and
return measured latency (seconds).

This gives an **apples-to-apples** comparison with the RL agent:
  • Both use the same GPU for forward-time measurement
  • Both use the same bandwidth model (capped at DISNET_BW_CAP)
  • Both use the same VGG-16 model weights

The function replicates exactly what ``main/run_DiSNet.py`` does:
  1. Load the network graph
  2. Select path (input_node → output_node)
  3. Determine optimal neighbourhoods for each group
  4. Compute partition info (field-of-view overlaps)
  5. Run ``opt_DiSNet()`` with real GPU inference per layer chunk
  6. Sum per-group inference times + inter-group forward-transfer times
  7. Return total latency in seconds

Module-import isolation
-----------------------
DiSNet's codebase uses ``import utils`` / ``import configurations`` etc.
which clash with RL_SL's own ``utils.py``.  We handle this by temporarily
saving conflicting entries from ``sys.modules``, importing DiSNet modules,
then restoring the originals.  The returned function/class objects keep
alive references to their own module globals, so they keep working after
the modules are removed from ``sys.modules``.
"""

import importlib
import logging
import os
import sys
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import torch

# ── Paths ──
_THIS_DIR = Path(__file__).resolve().parent
_PROJECT_ROOT = _THIS_DIR.parent
_MAIN_DIR = _PROJECT_ROOT / "main"

logger = logging.getLogger("disnet_live")
if not logger.handlers:
    _h = logging.StreamHandler()
    _h.setFormatter(logging.Formatter("%(name)s  %(levelname)s  %(message)s"))
    logger.addHandler(_h)
    logger.setLevel(logging.INFO)


# ──────────────────────────────────────────────────
# Isolated DiSNet imports
# ──────────────────────────────────────────────────
# We cache the imported objects so we only do the sys.modules dance once.
_DISNET_MODULES: Optional[Dict] = None


def _import_disnet_ecosystem() -> Dict:
    """
    Import DiSNet's core modules from the project root, avoiding name
    collisions with RL_SL's own ``utils.py``.

    Returns a dict of callables / modules we need.
    """
    global _DISNET_MODULES
    if _DISNET_MODULES is not None:
        return _DISNET_MODULES

    # Module names that DiSNet uses and that may collide with RL_SL
    conflict_names = [
        "utils", "configurations", "network", "inference",
        "field_vgg", "field_DiSNet", "models", "models.model_vgg16",
    ]

    # 1. Save and remove conflicting entries from sys.modules
    saved = {}
    for name in conflict_names:
        if name in sys.modules:
            saved[name] = sys.modules.pop(name)

    # 2. Prepend DiSNet paths so its imports resolve correctly
    added_paths = []
    for p in (_MAIN_DIR, _PROJECT_ROOT):
        ps = str(p)
        if ps not in sys.path:
            sys.path.insert(0, ps)
            added_paths.append(ps)

    try:
        # 3. Import DiSNet modules (order matters: configurations first)
        import configurations as disnet_cfg          # noqa: F811
        import utils as disnet_utils                 # noqa: F811
        from network import (                        # noqa: F811
            read_graph,
            select_path,
            determine_opt_neighbours,
        )
        from inference import (                      # noqa: F811
            opt_DiSNet,
            create_partition_input,
        )
        from models.model_vgg16 import VGG16         # noqa: F811

        _DISNET_MODULES = {
            "configurations": disnet_cfg,
            "disnet_utils": disnet_utils,
            "read_graph": read_graph,
            "select_path": select_path,
            "determine_opt_neighbours": determine_opt_neighbours,
            "opt_DiSNet": opt_DiSNet,
            "create_partition_input": create_partition_input,
            "VGG16": VGG16,
        }

    finally:
        # 4. Remove DiSNet modules from sys.modules so they don't pollute
        for name in list(sys.modules):
            if name in conflict_names or name.startswith("field_"):
                if name not in saved:
                    sys.modules.pop(name, None)

        # 5. Restore originals
        for name, mod in saved.items():
            sys.modules[name] = mod

        # 6. Clean up sys.path
        for ps in added_paths:
            try:
                sys.path.remove(ps)
            except ValueError:
                pass

    return _DISNET_MODULES


# ──────────────────────────────────────────────────
# Main runner
# ──────────────────────────────────────────────────

def run_disnet_on_network(
    network_id: int = 0,
    max_bandwidth: float = 15.0,
    num_runs: int = 1,
    input_node: int = 8,
    output_node: int = 4,
    energy_sensitivity: float = 0.5,
    device: str = "cpu",
) -> Dict:
    """
    Run DiSNet's full inference pipeline on a given network and return
    measured latency.

    Parameters
    ----------
    network_id : int
        Which network graph to load (0-3).
    max_bandwidth : float
        Bandwidth cap in Mbit/s (default 15, matching DISNET_BW_CAP).
    num_runs : int
        Number of inference runs to average.
    input_node, output_node : int
        Source and destination nodes in the mesh graph.
    energy_sensitivity : float
        DiSNet's energy-performance trade-off parameter.
    device : str
        "cpu" or "cuda:0".

    Returns
    -------
    dict with "latency_s", "latency_ms", "path", "devices", etc.
    """
    from torchvision import transforms
    from PIL import Image

    dm = _import_disnet_ecosystem()
    disnet_cfg   = dm["configurations"]
    disnet_utils = dm["disnet_utils"]
    read_graph   = dm["read_graph"]
    select_path  = dm["select_path"]
    determine_opt_neighbours = dm["determine_opt_neighbours"]
    opt_DiSNet          = dm["opt_DiSNet"]
    create_partition_input = dm["create_partition_input"]
    VGG16               = dm["VGG16"]

    find_split_ratio   = disnet_utils.find_split_ratio
    select_subset      = disnet_utils.select_subset
    cap_trans_rate     = disnet_utils.cap_trans_rate
    trans_time_forward = disnet_utils.trans_time_forward

    # ── Load model ──
    model = VGG16()
    model_dict = model.state_dict()
    weights_path = _MAIN_DIR / "vgg16-modify.pth"
    model_dict.update(
        torch.load(str(weights_path), map_location=device, weights_only=True)
    )
    model.load_state_dict(model_dict)
    model.eval()

    # ── Load input image ──
    input_path = _PROJECT_ROOT / "input" / "dog.jpg"
    if input_path.exists():
        input_image = Image.open(str(input_path))
        preprocess = transforms.Compose([
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                 std=[0.229, 0.224, 0.225]),
        ])
        input_batch = preprocess(input_image).unsqueeze(0)
    else:
        input_batch = torch.randn(1, 3, 224, 224)

    if device != "cpu" and torch.cuda.is_available():
        input_batch = input_batch.to(device)
        model.to(device)

    # ── Load network graph ──
    old_cwd = os.getcwd()
    os.chdir(str(_PROJECT_ROOT))
    try:
        G = read_graph(network_id)
    finally:
        os.chdir(old_cwd)

    max_par_partitions = disnet_cfg.max_par_partitions   # [6,5,4,3]
    device_pace_rate   = disnet_cfg.DEVICE_PACE_RATE     # 10

    # ── Path selection ──
    selected_path = select_path(G, input_node, output_node, energy_sensitivity)
    logger.info("Network %d: path %s → %s = %s",
                network_id, input_node, output_node, selected_path)

    # ── Device / split selection per group (identical to run_DiSNet.py) ──
    current_point_on_path = 0
    split_ratio = []
    devices = []
    trans_rate_forward = []
    par_trans_rate = []
    execution_path = []

    for i in range(len(max_par_partitions)):
        current_max_par_partitions = max_par_partitions[i]
        p = determine_opt_neighbours(
            G, selected_path, current_max_par_partitions,
            current_point_on_path, energy_sensitivity,
        )
        execution_path.append(p)
        current_point_on_path = selected_path.index(p)

        current_neighbours = []
        for n in G.neighbors(p):
            current_neighbours.append(
                [n, G.nodes[n]["weight"], G[p][n]["weight"]]
            )

        if current_point_on_path >= len(selected_path) - 1:
            path_point = current_point_on_path - 1
            next_device = selected_path[path_point]
            current_neighbours.append(
                [p, G.nodes[p]["weight"], G[p][next_device]["weight"]]
            )
            trans_rate_forward.append(
                G[p][selected_path[current_point_on_path - 1]]["weight"]
            )
        else:
            path_point = current_point_on_path + 1
            next_device = selected_path[path_point]
            current_neighbours.append(
                [p, G.nodes[p]["weight"], G[p][next_device]["weight"]]
            )
            trans_rate_forward.append(
                G[p][selected_path[current_point_on_path + 1]]["weight"]
            )

        if len(current_neighbours) < current_max_par_partitions:
            current_max_par_partitions = len(current_neighbours)
            h_split, dev, throughput = find_split_ratio(current_neighbours)
        else:
            subset = select_subset(
                current_neighbours, current_max_par_partitions
            )
            h_split, dev, throughput = find_split_ratio(subset)

        split_ratio.append(h_split)
        par_trans_rate.append(throughput)
        devices.append(dev)

    # Cap rates
    trans_rate_forward = cap_trans_rate(max_bandwidth, trans_rate_forward)
    par_trans_rate = cap_trans_rate(max_bandwidth, par_trans_rate)

    layer_range     = disnet_cfg.layer_range
    partition_input = create_partition_input(split_ratio)
    comp_rate       = split_ratio

    logger.info("  execution_path=%s  devices=%s",
                execution_path, [len(d) for d in devices])

    # ── Run inference ──
    latencies = []

    for t in range(num_runs):
        output = input_batch
        infer_time = []
        trans_time_seq = []

        with torch.no_grad():
            for j in range(len(max_par_partitions)):
                output, sub_infer_time = opt_DiSNet(
                    output,
                    layer_range[j],
                    partition_input[layer_range[j, 0]:layer_range[j, 1]],
                    par_trans_rate[j],
                    comp_rate[j],
                    split_ratio[j],
                    model,
                )

                fowrd_trans_time = 0
                if j < len(max_par_partitions) - 1:
                    if execution_path[j] == execution_path[j + 1]:
                        if devices[j] == devices[j + 1]:
                            fowrd_trans_time = 0
                        else:
                            fowrd_trans_time = trans_time_forward(
                                output, trans_rate_forward[j] * 10,
                                layer_range[j],
                            )
                    else:
                        fowrd_trans_time = trans_time_forward(
                            output, trans_rate_forward[j], layer_range[j],
                        )

                fowrd_trans_time = fowrd_trans_time / device_pace_rate
                trans_time_seq.append(fowrd_trans_time)
                infer_time.append(sub_infer_time)

        total_latency = float(np.sum(infer_time) + np.sum(trans_time_seq))
        latencies.append(total_latency)

    avg_latency = float(np.mean(latencies))

    result = {
        "latency_s": avg_latency,
        "latency_ms": avg_latency * 1000.0,
        "num_runs": num_runs,
        "path": selected_path,
        "execution_path": execution_path,
        "num_devices_per_group": [len(d) for d in devices],
        "all_latencies_s": latencies,
    }

    logger.info("Network %d DiSNet live latency: %.4f s (%.2f ms)",
                network_id, avg_latency, avg_latency * 1000.0)

    return result


def run_all_networks(
    max_bandwidth: float = 15.0,
    num_runs: int = 1,
    device: str = "cpu",
) -> Dict[int, Dict]:
    """Run DiSNet live on all 4 networks and return results per network."""
    # Lazy import to avoid circular dependency
    from config import DISNET_GRAPH_PATHS

    results = {}
    for net_id in range(len(DISNET_GRAPH_PATHS)):
        if not DISNET_GRAPH_PATHS[net_id].exists():
            logger.warning("Network %d graph not found, skipping", net_id)
            continue
        try:
            results[net_id] = run_disnet_on_network(
                network_id=net_id,
                max_bandwidth=max_bandwidth,
                num_runs=num_runs,
                device=device,
            )
        except Exception as e:
            logger.error("Failed to run DiSNet on network %d: %s", net_id, e)
            import traceback
            traceback.print_exc()
    return results


# ──────────────────────────────────────────────────
# CLI
# ──────────────────────────────────────────────────

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Run DiSNet live inference")
    parser.add_argument("--network", type=int, default=-1,
                        help="Network ID (0-3), -1 for all")
    parser.add_argument("--bandwidth", type=float, default=15.0)
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--device", type=str, default="cpu")
    args = parser.parse_args()

    dev = args.device
    if dev == "auto":
        dev = "cuda:0" if torch.cuda.is_available() else "cpu"

    if args.network >= 0:
        result = run_disnet_on_network(
            network_id=args.network,
            max_bandwidth=args.bandwidth,
            num_runs=args.runs,
            device=dev,
        )
        print(f"Network {args.network}: {result['latency_s']:.4f} s "
              f"({result['latency_ms']:.2f} ms)")
    else:
        results = run_all_networks(
            max_bandwidth=args.bandwidth,
            num_runs=args.runs,
            device=dev,
        )
        print("\n=== DiSNet Live Results ===")
        for net_id, res in sorted(results.items()):
            print(f"  Network {net_id}: {res['latency_s']:.4f} s "
                  f"({res['latency_ms']:.2f} ms)  "
                  f"path={res['path']}  devices={res['num_devices_per_group']}")
