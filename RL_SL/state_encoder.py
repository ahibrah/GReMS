"""
state_encoder.py – Encode the system state into a flat feature vector.

The state seen by the RL agent captures three categories:
  1. **Node features**   – compute capacity, current load  (per node)
  2. **Edge features**   – bandwidth, latency              (per node-pair)
  3. **Model features**  – cumulative FLOPs & activation size per vertical group

The encoder flattens everything into a single 1-D numpy array so it can be
fed into a standard MLP policy.
"""

from typing import Dict, List, Optional, Tuple

import numpy as np

from config import NUM_NODES, NUM_LAYERS, MAX_GROUPS, MODEL_CFG, BW_CONNECTED_THRESHOLD


# ─────────────────────────────────────────────
# Feature dimensions (for documentation & env)
# ─────────────────────────────────────────────

NODE_FEAT_DIM = 3       # [compute_capacity, current_load, degree]
EDGE_FEAT_DIM = 2       # [bandwidth, latency]
MODEL_FEAT_DIM = 2      # [cumulative_flops, activation_size]  per group
ADJ_FEAT_DIM = 1        # binary adjacency indicator per node-pair
MAX_NETWORKS = 4        # number of DiSNet networks (for one-hot encoding)

def state_dim(num_nodes: int = NUM_NODES, max_groups: int = MAX_GROUPS) -> int:
    """Return the total flat state vector length."""
    n_node = num_nodes * NODE_FEAT_DIM
    n_edge = num_nodes * (num_nodes - 1) * EDGE_FEAT_DIM  # exclude self-loops
    n_adj  = num_nodes * num_nodes                          # binary adjacency (incl. diagonal)
    n_model = max_groups * MODEL_FEAT_DIM
    n_net_id = MAX_NETWORKS                                 # one-hot network ID
    return n_node + n_edge + n_adj + n_model + n_net_id


# ─────────────────────────────────────────────
# Node features
# ─────────────────────────────────────────────

def encode_node_features(
    node_profiles: List[Dict],
    link_profiles: Optional[Dict] = None,
) -> np.ndarray:
    """
    Encode per-node features into an array of shape (num_nodes, NODE_FEAT_DIM).

    Features per node: [compute_capacity, current_load, degree].
    *degree* = number of connected neighbours (bandwidth > threshold),
    normalised by num_nodes.  This makes it easy for the MLP to identify
    well-connected hub candidates.

    Parameters
    ----------
    node_profiles : list[dict]
        Each dict has ``compute_capacity`` and ``current_load``.
    link_profiles : dict, optional
        Contains ``bandwidth`` matrix; used to compute node degree.
    """
    num_nodes = len(node_profiles)

    # Pre-compute per-node degree from adjacency
    degrees = np.zeros(num_nodes, dtype=np.float32)
    if link_profiles is not None:
        bw = np.array(link_profiles["bandwidth"], dtype=np.float32)
        adj = (bw > BW_CONNECTED_THRESHOLD).astype(np.float32)
        np.fill_diagonal(adj, 0.0)  # exclude self-loops for degree count
        degrees = adj.sum(axis=1) / num_nodes  # normalised

    feats = []
    for idx, np_ in enumerate(node_profiles):
        feats.append([
            np_["compute_capacity"],
            np_["current_load"],
            degrees[idx],
        ])
    return np.array(feats, dtype=np.float32)


# ─────────────────────────────────────────────
# Edge (link) features
# ─────────────────────────────────────────────

def encode_edge_features(link_profiles: Dict) -> np.ndarray:
    """
    Encode pairwise link features, excluding self-loops.

    Returns shape (num_nodes*(num_nodes-1), EDGE_FEAT_DIM).
    """
    bw = np.array(link_profiles["bandwidth"], dtype=np.float32)
    lat = np.array(link_profiles["latency"], dtype=np.float32)
    num_nodes = bw.shape[0]

    feats = []
    for i in range(num_nodes):
        for j in range(num_nodes):
            if i != j:
                feats.append([bw[i, j], lat[i, j]])
    return np.array(feats, dtype=np.float32)


# ─────────────────────────────────────────────
# Adjacency features (binary connectivity)
# ─────────────────────────────────────────────

def encode_adjacency(link_profiles: Dict) -> np.ndarray:
    """
    Produce a flat binary adjacency vector from link bandwidth.

    A pair (i,j) is marked *connected* (1.0) when its bandwidth exceeds
    ``BW_CONNECTED_THRESHOLD``; otherwise 0.0.  Self-loops are 1.0.

    Returns shape (num_nodes * num_nodes,).
    """
    bw = np.array(link_profiles["bandwidth"], dtype=np.float32)
    adj = (bw > BW_CONNECTED_THRESHOLD).astype(np.float32)
    np.fill_diagonal(adj, 1.0)
    return adj.flatten()


# ─────────────────────────────────────────────
# Model features (per vertical group)
# ─────────────────────────────────────────────

def encode_model_features(
    layer_profiles: List[Dict],
    group_boundaries: Optional[List[int]] = None,
    max_groups: int = MAX_GROUPS,
) -> np.ndarray:
    """
    Encode model features aggregated per vertical group.

    Parameters
    ----------
    layer_profiles : list[dict]
        Output from ``profiling.profile_all_layers()``.
    group_boundaries : list[int], optional
        Indices where vertical splits occur.
        E.g. ``[0, 3, 6, 9]`` means group-0 = layers 0-2, group-1 = layers 3-5, …
        If *None*, layers are split evenly into *max_groups*.
    max_groups : int
        Number of groups; unused groups are zero-padded.

    Returns
    -------
    np.ndarray of shape (max_groups, MODEL_FEAT_DIM)
    """
    num_layers = len(layer_profiles)

    # Default: even split
    if group_boundaries is None:
        group_boundaries = np.linspace(0, num_layers, max_groups + 1, dtype=int).tolist()
    else:
        # Ensure the last boundary covers all layers
        if group_boundaries[-1] != num_layers:
            group_boundaries = list(group_boundaries) + [num_layers]

    feats = np.zeros((max_groups, MODEL_FEAT_DIM), dtype=np.float32)

    for g in range(min(max_groups, len(group_boundaries) - 1)):
        start = group_boundaries[g]
        end = group_boundaries[g + 1]
        group_flops = sum(lp["flops"] for lp in layer_profiles[start:end])
        group_act = max(
            (lp["activation_size"] for lp in layer_profiles[start:end]),
            default=0,
        )
        feats[g, 0] = group_flops
        feats[g, 1] = group_act

    return feats


# ─────────────────────────────────────────────
# Full state encoder
# ─────────────────────────────────────────────

def encode_state(
    node_profiles: List[Dict],
    link_profiles: Dict,
    layer_profiles: List[Dict],
    group_boundaries: Optional[List[int]] = None,
    max_groups: int = MAX_GROUPS,
    normalize: bool = True,
    network_id: Optional[int] = None,
) -> np.ndarray:
    """
    Build the complete flat state vector.

    Parameters
    ----------
    node_profiles, link_profiles, layer_profiles
        Outputs from the profiling module.
    group_boundaries : list[int], optional
        Vertical split boundaries (see ``encode_model_features``).
    max_groups : int
        Maximum number of vertical groups.
    normalize : bool
        If True, z-score normalize each feature block independently.
    network_id : int, optional
        Index of the current DiSNet network (0-3).  Encoded as a one-hot
        vector so the agent can learn per-topology strategies.

    Returns
    -------
    np.ndarray of shape (state_dim,)
    """
    node_feats = encode_node_features(node_profiles, link_profiles).flatten()
    edge_feats = encode_edge_features(link_profiles).flatten()
    adj_feats  = encode_adjacency(link_profiles)
    model_feats = encode_model_features(
        layer_profiles, group_boundaries, max_groups
    ).flatten()

    # Network identity one-hot (helps the MLP learn per-topology strategies)
    net_id_feats = np.zeros(MAX_NETWORKS, dtype=np.float32)
    if network_id is not None and 0 <= network_id < MAX_NETWORKS:
        net_id_feats[network_id] = 1.0

    if normalize:
        node_feats = _zscore(node_feats)
        edge_feats = _zscore(edge_feats)
        model_feats = _zscore(model_feats)
        # adjacency is binary {0,1} — do NOT normalize
        # net_id is one-hot — do NOT normalize

    return np.concatenate([node_feats, edge_feats, adj_feats, model_feats, net_id_feats]).astype(np.float32)


def _zscore(arr: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    """Zero-mean, unit-variance normalization."""
    mu = arr.mean()
    std = arr.std()
    if std < eps:
        return arr - mu
    return (arr - mu) / std
