"""
run_rl_live.py – LUT-based latency estimator for the RL split plan.

Uses the same timing model as DiSNet/MODNN so all three are comparable.

Plan keys: group_sizes, chunks, hub_node, assignment.

Spatial groups (Conv/Pool): 3-phase RECV → COMPUTE → SEND per group.
FC groups (Linear): hub runs alone, no RECV/SEND, compute /= DPR.
All transfers: t = data_bytes / (bw_MBps × 1024²) × 1000 ms, then / DPR.
Spatial compute: raw LUT time (no DPR scaling, mirrors DiSNet convention).
"""

from typing import Dict, List, Optional

import numpy as np
from config import (
    COMPUTE_SLOWDOWN_MAX,
    DEVICE_PACE_RATE,
    IOT_REF_WEIGHT,
    LAYER_IOT_FWD_MS,
    LAYER_SPATIAL_OUT,
    MODEL_CFG,
    NUM_LAYERS,
)
from config import (
    DEVICE_SCALING_DIMINISHING_RETURN,
    OVERHEAD_REMOTE_NODE_SETUP,
    OVERHEAD_PER_CHUNK,
    OVERHEAD_PER_DATA_TRANSFER,
)





# ── Helpers ────────────────────────────────────────────────────────────────

def _is_spatial(layer_idx: int) -> bool:
    """True if layer operates on a 4-D feature map (Conv or MaxPool)."""
    return MODEL_CFG[layer_idx][0] in ("C", "M")





def _transfer_ms(data_bytes: float, src: int, dst: int,
                  bw: np.ndarray, lat: np.ndarray) -> float:
    """Transfer time (ms): data_bytes / (bw_MBps × 1024²) × 1000 + latency_ms."""
    if src == dst:
        return 0.0
    bw_val = bw[src][dst]
    if bw_val <= 0:
        return 1e6   # no link
    if np.isinf(bw_val):
        return float(lat[src][dst])
    return data_bytes / (bw_val * 1024.0 * 1024.0) * 1000.0 + float(lat[src][dst])


# ── Main public function ───────────────────────────────────────────────────

def measure_rl_plan_latency_ms(
    plan: Dict,
    link_profiles: Dict,
    device,
    node_profiles: Optional[List[Dict]] = None,
    warmup: int = 3,   # unused – kept for API compatibility
    repeats: int = 10,  # unused – kept for API compatibility
) -> float:
    """
    LUT-based end-to-end latency (ms) for the RL split plan.

    Spatial: compute = LAYER_IOT_FWD_MS[l] * chunk_fraction * IOT_REF_WEIGHT / node_weight
    FC:      compute = same / DPR, no RECV/SEND, hub runs full tensor alone.
    Transfers always divided by DEVICE_PACE_RATE (DiSNet convention).
    """
    group_sizes: List[int] = plan["group_sizes"]
    chunks:      List[int] = plan["chunks"]
    hub:         int       = plan["hub_node"]
    assignment:  List[List[int]] = plan["assignment"]

    bw  = np.array(link_profiles["bandwidth"], dtype=float)  # MB/s
    lat = np.array(link_profiles["latency"],   dtype=float)  # ms

    # Build node-weight and background-load lookups from node_profiles
    node_weight_map: Dict[int, float] = {}
    node_load_map:   Dict[int, float] = {}
    if node_profiles:
        for entry in node_profiles:
            nid = int(entry["node_id"])
            node_weight_map[nid] = float(entry["compute_capacity"])
            node_load_map[nid]   = float(entry.get("current_load", 0.0))

    def _node_weight(nid: int) -> float:
        return max(node_weight_map.get(nid, IOT_REF_WEIGHT), 1e-6)

    def _effective_speedup(node_weight: float) -> float:
        """Sublinear device scaling: diminishing returns from heterogeneity."""
        return 1.0 + DEVICE_SCALING_DIMINISHING_RETURN * max(node_weight - 1.0, 0.0)

    def _bg_slowdown(nid: int) -> float:
        """M/M/1 compute slowdown from background load: 1/(1-ρ), capped."""
        rho = node_load_map.get(nid, 0.0)
        rho = max(0.0, min(rho, 1.0 - 1e-6))  # guard against ρ ≥ 1
        return min(1.0 / (1.0 - rho), COMPUTE_SLOWDOWN_MAX)

    total_ms     = 0.0
    layer_offset = 0

    for g, g_size in enumerate(group_sizes):
        if g_size == 0:
            continue

        g_end    = min(layer_offset + g_size, NUM_LAYERS)
        n_chunks = max(1, chunks[g]) if g < len(chunks) else 1
        assigned = assignment[g][:n_chunks] if g < len(assignment) else [hub]

        # FC layers cannot be horizontally chunked.
        is_all_spatial = all(
            _is_spatial(layer_offset + i)
            for i in range(g_size)
            if layer_offset + i < NUM_LAYERS
        )
        if not is_all_spatial:  # FC group: hub-only, no chunking
            n_chunks = 1
            assigned = [hub]

        n_act  = min(n_chunks, len(assigned))
        active = assigned[:n_act]

        remote_workers = [n for n in set(active) if n != hub]
        has_remote     = len(remote_workers) > 0

        # Add per-remote-node setup overhead (connection, GPU memory, etc.).
        total_ms += len(remote_workers) * OVERHEAD_REMOTE_NODE_SETUP

        # Weight-proportional split: frac_j = Σ(w_j for slots assigned to j) / Σ(all active weights).
        # Stronger nodes get proportionally more rows → all workers finish at ~the same time,
        # bottleneck ≈ T * IOT_REF_WEIGHT / Σ(weights).  Matches DiSNet's find_split_ratio logic.
        if is_all_spatial and n_act > 1:
            H_in = LAYER_SPATIAL_OUT[layer_offset - 1] if layer_offset > 0 else 224
            _node_w: Dict[int, float] = {}
            for nid in active:
                _node_w[nid] = _node_w.get(nid, 0.0) + _node_weight(nid)
            _total_w  = sum(_node_w.values())
            node_frac = {nid: tw / _total_w for nid, tw in _node_w.items()}
        else:
            H_in      = 1
            node_frac = {nid: 1.0 for nid in set(active)}

        # ── 1. RECV: hub sends each remote worker its proportional input slice ──
        if has_remote:
            if layer_offset == 0:
                total_in_bytes = 3 * 224 * 224 * 4.0
            else:
                total_in_bytes = float(MODEL_CFG[layer_offset - 1][4]) * 4.0
            recv_ms = max(
                _transfer_ms(node_frac[w] * total_in_bytes, hub, w, bw, lat)
                for w in remote_workers
            )
            total_ms += recv_ms / DEVICE_PACE_RATE
            total_ms += OVERHEAD_PER_DATA_TRANSFER

        # ── 2. COMPUTE via LUT  ────────────────────────────────────────────
        compute_ms = 0.0
        if is_all_spatial and n_act > 1:
            # Each node processes its weight-proportional row slice + 4 FoV overlap rows.
            # Because frac_j * T / w_j = T / Σw for all j, all workers finish together.
            for nid, frac in node_frac.items():
                w_j      = _node_weight(nid)
                speedup  = _effective_speedup(w_j)
                slowdown = _bg_slowdown(nid)
                fov_frac = min(frac + 4.0 / H_in, 1.0)  # proportional share + FoV overlap
                group_ms = sum(
                    LAYER_IOT_FWD_MS[li] * fov_frac * IOT_REF_WEIGHT / speedup * slowdown
                    for li in range(layer_offset, g_end)
                )
                if group_ms > compute_ms:
                    compute_ms = group_ms
        else:
            # Single worker (or FC group): use the assigned node's weight.
            nid = active[0] if active else hub
            w_j = _node_weight(nid)
            speedup  = _effective_speedup(w_j)
            slowdown = _bg_slowdown(nid)
            compute_ms = sum(
                LAYER_IOT_FWD_MS[li] * IOT_REF_WEIGHT / speedup * slowdown
                for li in range(layer_offset, g_end)
            )

        # For FC groups the net effect in DiSNet is raw_time / DPR.
        if not is_all_spatial:
            compute_ms /= DEVICE_PACE_RATE

        total_ms += compute_ms
        # Add per-chunk synchronization overhead (packing, unpacking, etc.).
        total_ms += n_chunks * OVERHEAD_PER_CHUNK

        # ── 3. SEND per layer: remote workers → hub ────────────────────────
        if has_remote and is_all_spatial:
            for li in range(layer_offset, g_end):
                act_elems = float(MODEL_CFG[li][4])
                send_ms   = max(
                    _transfer_ms(node_frac[w] * act_elems * 4.0, w, hub, bw, lat)
                    for w in remote_workers
                )
                total_ms += send_ms / DEVICE_PACE_RATE
                total_ms += OVERHEAD_PER_DATA_TRANSFER

        layer_offset += g_size

    return float(total_ms)
