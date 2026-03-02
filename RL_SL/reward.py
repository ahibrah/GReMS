"""
reward.py - Reward computation for the split-inference RL agent.

Latency model: **One Global Orchestrator Hub + Workers (Star Topology)**

Architecture:
  The agent selects a single global hub (orchestrator) node.  Each
  vertical group's horizontal chunks are assigned to worker nodes.
  ALL inter-node communication passes through the hub.

Cost model per group [start, end) with C chunks on workers w[0..C-1]:

  1. **RECV at group start** – hub scatters input partitions (with
     single-layer FoV halo) to remote workers (those ≠ hub).
     Hub-local chunks have zero transfer cost.

  2. **Per-layer compute** – fwd_ms / C × per_layer_fov × capacity_scale.
     Same-node chunks execute sequentially; cross-node is a parallel
     bottleneck.

  3. **Per-layer SEND** (after each Conv/Pool) – remote workers send
     trimmed output partitions back to hub.  Parallel bottleneck.

  4. **Single-chunk groups on remote workers** – if C == 1 and
     worker ≠ hub, we add RECV (hub → worker) at group start and
     SEND (worker → hub) at group end, so the hub always has the
     assembled output before the next group.

  5. **FC layers** – no horizontal split, compute on assigned node(s).

  Final total is divided by DEVICE_PACE_RATE to match DiSNet's
  time convention (opt_DiSNet returns t/device_pace_rate).
"""

from typing import Dict, List, Optional, Tuple

import numpy as np

from config import (
    ALPHA,
    DEVICE_PACE_RATE,
    LAYER_KERNEL_CFG,
    LAYER_SPATIAL_OUT,
    NUM_NODES,
)


# --------------------------------------------------
# Helper: single link transfer time
# --------------------------------------------------

def _transfer_ms(
    data_bytes: float,
    src: int,
    dst: int,
    bandwidth: np.ndarray,
    link_lat: np.ndarray,
) -> float:
    """Transfer time (ms) for a single src → dst link."""
    if src == dst:
        return 0.0
    bw = bandwidth[src][dst]
    if bw <= 0:
        return 1e6  # no connection → very large cost
    if np.isinf(bw):
        return float(link_lat[src][dst])
    return (data_bytes / (bw * 1024 * 1024)) * 1000.0 + float(link_lat[src][dst])


def _max_transfer_ms(
    data_bytes: float,
    src_nodes: List[int],
    dst_nodes: List[int],
    bandwidth: np.ndarray,
    link_lat: np.ndarray,
) -> float:
    """Bottleneck transfer time (ms) across all (src → dst) pairs."""
    worst = 0.0
    for src in src_nodes:
        for dst in dst_nodes:
            if src == dst:
                continue
            t = _transfer_ms(data_bytes, src, dst, bandwidth, link_lat)
            if t > worst:
                worst = t
    return worst


# --------------------------------------------------
# Per-layer FoV overhead (single-layer receptive field)
# --------------------------------------------------

def _single_layer_fov_overhead(layer_idx: int, n_chunks: int) -> float:
    """
    FoV overhead multiplier for a single layer.

    For Conv(k=3, s=1): r = 3, overhead ≈ 1 + 2*C/H  (tiny)
    For Pool(k=2, s=2): r = 2, overhead ≈ 1 + 1*C/H  (tiny)
    """
    if n_chunks <= 1:
        return 1.0
    if layer_idx >= len(LAYER_KERNEL_CFG):
        return 1.0

    k, s, _p = LAYER_KERNEL_CFG[layer_idx]
    if k == 0:  # FC layer
        return 1.0

    # Input spatial height for this layer
    if layer_idx == 0:
        H_in = 224.0
    elif layer_idx - 1 < len(LAYER_SPATIAL_OUT):
        H_in = float(LAYER_SPATIAL_OUT[layer_idx - 1])
    else:
        return 1.0
    if H_in <= 0:
        return 1.0

    r = float(k)
    ideal_rows = H_in / n_chunks
    actual_rows = ideal_rows + (r - 1)
    overhead = actual_rows / ideal_rows
    overhead = min(overhead, float(n_chunks))  # cap at C
    return overhead


# --------------------------------------------------
# Latency estimation from a split plan (star topology)
# --------------------------------------------------

def estimate_latency(
    group_sizes: List[int],
    chunks: List[int],
    hub_node: int,
    assignment: List[List[int]],
    layer_profiles: List[Dict],
    node_profiles: List[Dict],
    link_profiles: Dict,
) -> float:
    """
    Estimate end-to-end inference latency (ms) for a split plan
    with one global orchestrator hub and star-topology communication.

    All inter-node transfers pass through ``hub_node``.  Workers that
    ARE the hub pay zero transfer cost for their chunks.

    Compute is scaled by ``DEVICE_PACE_RATE × (max_cap / eff)`` and
    the entire total is divided by ``DEVICE_PACE_RATE``, matching
    DiSNet's convention ``return t / device_pace_rate``.

    Parameters
    ----------
    group_sizes : list[int]
        Consecutive layer counts per vertical group (sum = NUM_LAYERS).
    chunks : list[int]
        Horizontal parallel chunks per group.
    hub_node : int
        The global orchestrator node through which all transfers flow.
    assignment : list[list[int]]
        assignment[g][c] → node_id for group g, chunk c.
    layer_profiles, node_profiles, link_profiles :
        Profiling data (see profiling.py).

    Returns
    -------
    float - estimated total latency in milliseconds.
    """
    bandwidth = np.array(link_profiles["bandwidth"])
    link_lat = np.array(link_profiles["latency"])

    max_cap = max(n["compute_capacity"] for n in node_profiles)

    total_cost = 0.0
    layer_offset = 0

    for g in range(len(group_sizes)):
        g_size = group_sizes[g]
        if g_size == 0:
            continue

        n_chunks = chunks[g] if g < len(chunks) else 1
        assigned = assignment[g] if g < len(assignment) else [0]
        n_act = min(n_chunks, len(assigned))
        active = assigned[:n_act]

        # Identify remote workers (those that aren't the hub)
        distinct = list(set(active))
        remote_workers = [n for n in distinct if n != hub_node]
        has_remote = len(remote_workers) > 0

        group_end = min(layer_offset + g_size, len(layer_profiles))

        # -- RECV at group start: hub → remote workers ---------------
        # Hub sends input partitions to remote workers.
        # Data is already at hub from previous group's SEND (or from
        # the initial input).
        if has_remote:
            fov_oh = _single_layer_fov_overhead(layer_offset, n_act)
            if layer_offset > 0:
                in_bytes = (
                    layer_profiles[layer_offset - 1]["activation_size"]
                    * 4.0 / n_act
                ) * fov_oh
            else:
                in_bytes = (3 * 224 * 224 * 4.0 / n_act) * fov_oh
            total_cost += _max_transfer_ms(
                in_bytes, [hub_node], remote_workers, bandwidth, link_lat,
            )

        # -- Per-layer processing ------------------------------------
        for l in range(layer_offset, group_end):
            lp = layer_profiles[l]
            fwd_ms = lp["forward_time_ms"]
            ltype = lp["layer_type"]
            act_size = lp["activation_size"]

            # -- Conv / Pool with horizontal splitting ----------------
            if ltype in ("C", "M") and n_act > 1:
                fov_oh = _single_layer_fov_overhead(l, n_act)
                chunk_fwd = (fwd_ms / n_act) * fov_oh

                # Compute: same-node sequential, cross-node parallel
                node_counts: Dict[int, int] = {}
                for nid in active:
                    node_counts[nid] = node_counts.get(nid, 0) + 1

                per_node_t: Dict[int, float] = {}
                for nid, cnt in node_counts.items():
                    cap = node_profiles[nid]["compute_capacity"]
                    load = node_profiles[nid]["current_load"]
                    eff = cap * (1.0 - load) + 1e-9
                    scale = DEVICE_PACE_RATE * (max_cap / eff)
                    per_node_t[nid] = cnt * chunk_fwd * scale

                total_cost += max(per_node_t.values())

                # Per-layer SEND: remote workers → hub (trimmed output)
                if has_remote:
                    chunk_out_bytes = act_size * 4.0 / n_act
                    total_cost += _max_transfer_ms(
                        chunk_out_bytes, remote_workers, [hub_node],
                        bandwidth, link_lat,
                    )

            # -- FC layer or single-chunk -----------------------------
            else:
                nid = active[0]
                cap = node_profiles[nid]["compute_capacity"]
                load = node_profiles[nid]["current_load"]
                eff = cap * (1.0 - load) + 1e-9
                scale = DEVICE_PACE_RATE * (max_cap / eff)
                total_cost += fwd_ms * scale

        # -- End-of-group: ensure data is at hub -----------------------
        # If single-chunk on a remote worker, output lives there.
        # Send it back to hub so next group can access it.
        if n_act == 1 and active[0] != hub_node:
            end_act_bytes = layer_profiles[group_end - 1]["activation_size"] * 4.0
            total_cost += _transfer_ms(
                end_act_bytes, active[0], hub_node, bandwidth, link_lat,
            )
        # Multi-chunk groups: after final SEND, data is already at hub.

        layer_offset += g_size

    # Divide by DEVICE_PACE_RATE — matching DiSNet convention
    return float(total_cost / DEVICE_PACE_RATE)


# --------------------------------------------------
# Reward function
# --------------------------------------------------

def compute_reward(latency: float, alpha: float = ALPHA) -> float:
    """
    reward = -alpha * log(latency).

    Log-scale compresses the huge latency range (100ms–100 000ms) into
    a manageable reward signal (~-4 to -18), preventing catastrophic
    outliers from destabilising the critic.
    """
    latency = max(latency, 1.0)  # avoid log(0)
    return -alpha * np.log(latency)


def compute_reward_from_plan(
    group_sizes: List[int],
    chunks: List[int],
    hub_node: int,
    assignment: List[List[int]],
    layer_profiles: List[Dict],
    node_profiles: List[Dict],
    link_profiles: Dict,
    alpha: float = ALPHA,
) -> tuple:
    """Estimate latency and compute reward in one call. Returns (reward, latency)."""
    lat = estimate_latency(
        group_sizes, chunks, hub_node, assignment,
        layer_profiles, node_profiles, link_profiles,
    )
    return compute_reward(lat, alpha), lat
