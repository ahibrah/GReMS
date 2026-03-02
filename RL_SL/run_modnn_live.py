"""
run_modnn_live.py – Run MODNN's actual inference on a given network and
return measured latency (seconds).

This gives an **apples-to-apples** comparison with the RL agent:
  • Both use the same GPU for forward-time measurement
  • Both use the same bandwidth model (capped at DISNET_BW_CAP)
  • Both use the same VGG-16 model weights

The function replicates exactly what ``main/run_DiSNet.py`` does for MODNN:
  1. Load the network graph
  2. Collect neighbours of the input_node + the input_node itself
  3. Cap number of devices to max_par_partitions[0]
  4. Compute split ratios via find_split_ratio()
  5. Build partition info for all 18 conv layers
  6. Run ``opt_modnn()`` with real GPU inference per layer chunk
  7. Return total latency in seconds

Module-import isolation
-----------------------
DiSNet's codebase uses ``import utils`` / ``import configurations`` etc.
which clash with RL_SL's own ``utils.py``.  We handle this by temporarily
saving conflicting entries from ``sys.modules``, importing DiSNet modules,
then restoring the originals.
"""

import logging
import os
import sys
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import torch

# ── Paths ──
_THIS_DIR = Path(__file__).resolve().parent
_PROJECT_ROOT = _THIS_DIR.parent
_MAIN_DIR = _PROJECT_ROOT / "main"

logger = logging.getLogger("modnn_live")
if not logger.handlers:
    _h = logging.StreamHandler()
    _h.setFormatter(logging.Formatter("%(name)s  %(levelname)s  %(message)s"))
    logger.addHandler(_h)
    logger.setLevel(logging.INFO)


# ──────────────────────────────────────────────────
# Isolated DiSNet/MODNN imports
# ──────────────────────────────────────────────────
_MODNN_MODULES: Optional[Dict] = None


def _import_modnn_ecosystem() -> Dict:
    """
    Import DiSNet's core modules (used by MODNN) from the project root,
    avoiding name collisions with RL_SL's own ``utils.py``.

    Returns a dict of callables / modules we need.
    """
    global _MODNN_MODULES
    if _MODNN_MODULES is not None:
        return _MODNN_MODULES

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
        from network import read_graph               # noqa: F811
        from inference import (                      # noqa: F811
            opt_modnn,
            get_partiton_info,
        )
        from models.model_vgg16 import VGG16         # noqa: F811

        _MODNN_MODULES = {
            "configurations": disnet_cfg,
            "disnet_utils": disnet_utils,
            "read_graph": read_graph,
            "opt_modnn": opt_modnn,
            "get_partiton_info": get_partiton_info,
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

    return _MODNN_MODULES


# ──────────────────────────────────────────────────
# Main runner
# ──────────────────────────────────────────────────

def run_modnn_on_network(
    network_id: int = 0,
    max_bandwidth: float = 15.0,
    num_runs: int = 1,
    input_node: int = 8,
    device: str = "cpu",
) -> Dict:
    """
    Run MODNN's full inference pipeline on a given network and return
    measured latency.

    MODNN uses only the input_node's immediate neighbours (horizontal
    splitting across all layers with a uniform partition).

    Parameters
    ----------
    network_id : int
        Which network graph to load (0-3).
    max_bandwidth : float
        Bandwidth cap in Mbit/s (default 15, matching DISNET_BW_CAP).
    num_runs : int
        Number of inference runs to average.
    input_node : int
        Source node in the mesh graph.
    device : str
        "cpu" or "cuda:0".

    Returns
    -------
    dict with "latency_s", "latency_ms", "num_devices", etc.
    """
    from torchvision import transforms
    from PIL import Image

    dm = _import_modnn_ecosystem()
    disnet_cfg       = dm["configurations"]
    disnet_utils     = dm["disnet_utils"]
    read_graph       = dm["read_graph"]
    opt_modnn        = dm["opt_modnn"]
    get_partiton_info = dm["get_partiton_info"]
    VGG16            = dm["VGG16"]

    find_split_ratio = disnet_utils.find_split_ratio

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

    # ── MODNN device selection (identical to run_DiSNet.py) ──
    # Collect neighbours of input_node + input_node itself
    modnn_devices = []
    for m_n in G.neighbors(input_node):
        modnn_devices.append(
            [m_n, G.nodes[m_n]["weight"], G[input_node][m_n]["weight"]]
        )
    modnn_devices.append([input_node, G.nodes[input_node]["weight"], 0])

    num_devices_modnn = len(modnn_devices)
    num_splits = max_par_partitions[0]  # max parallel partitions for first group

    if num_devices_modnn > num_splits:
        sub_modnn_devices = modnn_devices[:num_splits]
        num_devices_modnn = len(sub_modnn_devices)
        comp_rate_modnn, device_modnn, in_throughput_modnn = find_split_ratio(
            sub_modnn_devices
        )
        trans_rate_modnn = in_throughput_modnn
    else:
        comp_rate_modnn, device_modnn, in_throughput_modnn = find_split_ratio(
            modnn_devices
        )
        trans_rate_modnn = in_throughput_modnn

    if trans_rate_modnn > max_bandwidth:
        trans_rate_modnn = max_bandwidth

    logger.info(
        "Network %d MODNN: %d devices (nodes=%s), comp_rate=%s, trans_rate=%.2f",
        network_id, num_devices_modnn, device_modnn, comp_rate_modnn,
        trans_rate_modnn,
    )

    # ── Build partition info for all 18 conv layers ──
    partition_input = []
    _num_dev = num_devices_modnn  # local copy for layer-dependent capping
    for m in range(0, 18):
        layer_num_dev = _num_dev
        if m > 12:
            if layer_num_dev > max_par_partitions[3]:
                layer_num_dev = max_par_partitions[3]
        partition = get_partiton_info(m, m, layer_num_dev)
        partition_input.append(partition)

    # ── Run inference ──
    latencies = []

    for t in range(num_runs):
        with torch.no_grad():
            output, infer_time_modnn, sub_trans_time = opt_modnn(
                input_batch, partition_input, trans_rate_modnn,
                comp_rate_modnn, model,
            )
        latencies.append(float(infer_time_modnn))

    avg_latency = float(np.mean(latencies))

    result = {
        "latency_s": avg_latency,
        "latency_ms": avg_latency * 1000.0,
        "num_runs": num_runs,
        "num_devices": num_devices_modnn,
        "device_nodes": device_modnn,
        "comp_rate": comp_rate_modnn,
        "trans_rate": trans_rate_modnn,
        "all_latencies_s": latencies,
    }

    logger.info(
        "Network %d MODNN live latency: %.4f s (%.2f ms)",
        network_id, avg_latency, avg_latency * 1000.0,
    )

    return result


def run_all_networks(
    max_bandwidth: float = 15.0,
    num_runs: int = 1,
    device: str = "cpu",
) -> Dict[int, Dict]:
    """Run MODNN live on all 4 networks and return results per network."""
    from config import DISNET_GRAPH_PATHS

    results = {}
    for net_id in range(len(DISNET_GRAPH_PATHS)):
        if not DISNET_GRAPH_PATHS[net_id].exists():
            logger.warning("Network %d graph not found, skipping", net_id)
            continue
        try:
            results[net_id] = run_modnn_on_network(
                network_id=net_id,
                max_bandwidth=max_bandwidth,
                num_runs=num_runs,
                device=device,
            )
        except Exception as e:
            logger.error("Failed to run MODNN on network %d: %s", net_id, e)
            import traceback
            traceback.print_exc()
    return results


# ──────────────────────────────────────────────────
# CLI
# ──────────────────────────────────────────────────

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Run MODNN live inference")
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
        result = run_modnn_on_network(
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
        print("\n=== MODNN Live Results ===")
        for net_id, res in sorted(results.items()):
            print(f"  Network {net_id}: {res['latency_s']:.4f} s "
                  f"({res['latency_ms']:.2f} ms)  "
                  f"devices={res['device_nodes']}  "
                  f"num_devices={res['num_devices']}")
