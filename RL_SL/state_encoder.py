"""
state_encoder.py – Encode the system state into a fixed-size topology-agnostic
feature vector.

Design principle
----------------
The observation is split into two complementary parts:

**Aggregate statistics (topology-size-invariant):**
  Mean/std/min/max over nodes and links are inherently size-invariant so a
  single model works for 3-node AND 20-node networks.

**Per-node + adjacency (topology-specific, zero-padded):**
  The agent selects *concrete node IDs* (hub=3, worker=7), so it must be
  able to look up the actual properties of each candidate node and know which
  nodes are actually connected.  Without this the agent cannot learn to prefer
  high-compute, well-connected nodes — it would just select IDs randomly.
  Vectors are zero-padded to MAX_NODES so the observation dimension is fixed.

Observation blocks
------------------
1. Node stats     – mean, std, min, max of [compute_capacity, current_load,
                    effective_capacity, degree]
                    → 4 × 4 = 16 dims
2. Link stats     – mean, std, min, max of [bandwidth, latency] for all pairs
                    → 4 × 2 = 8 dims
3. Topology meta  – [num_nodes_norm, edge_density, mean/min/max_degree_norm]
                    → 5 dims
4. Model features – cumulative FLOPs & max activation size per vertical group
                    → MAX_GROUPS × 2 = 12 dims
5. Topo structure – generalizable structural graph features (replaces old network-ID
                    one-hot which caused memorization instead of generalization):
                    clustering mean/std, transitivity, assortativity, avg path length,
                    diameter, degree stats (max/min/std), triangle density,
                    algebraic connectivity.
                    → TOPO_STRUCT_DIM = 15 dims
6. Per-node feats – [compute_capacity_norm, current_load, effective_capacity_norm,
                    degree_norm] per slot, zero-padded to MAX_NODES slots.
                    effective_capacity = compute_capacity * (1 - current_load),
                    directly encoding how much usable compute each node offers now.
                    → MAX_NODES × 4 = 80 dims
7. Adjacency UTri – upper-triangle of binary adjacency matrix, zero-padded to
                    MAX_NODES × MAX_NODES, flattened
                    → MAX_NODES*(MAX_NODES-1)//2 = 190 dims

8. Path/hub info  – per-node features that guide hub selection:
                    [path_flag, hub_score_norm] per slot,
                    zero-padded to MAX_NODES slots.
                    path_flag=1 if the node lies on the src→dst shortest path;
                    hub_score_norm = compute_capacity × Σbw_to_path_nodes,
                    normalised by the network maximum.
                    → MAX_NODES × 2 = 40 dims

9. Layer split costs – [activation_size_norm, cumulative_flops_fraction] at each
                    of the NUM_LAYERS=21 possible split boundaries.
                    activation_size_norm: normalised to [0,1] by maximum — guides
                    cheap transfer-point selection (low after MaxPool).
                    cumulative_flops_fraction: fraction of total VGG-16 FLOPs
                    completed after layer i — guides proportional chunk allocation
                    (heavy groups need more workers).
                    → NUM_LAYERS × 2 = 42 dims

10. Bottleneck BW   – pairwise min-path-bandwidth upper triangle, same layout as
                    Block 7 adjacency. Entry (i,j) = min bandwidth on the
                    shortest path between nodes i and j, normalised by
                    BW_NORM_SCALE. Low values directly flag worker pairs that
                    are risky to place on opposite sides of a group boundary,
                    e.g. nodes 1 and 4 connected via a 16 Mbit/s link.
                    → MAX_NODES*(MAX_NODES-1)//2 = 190 dims

Total (default): 16 + 8 + 5 + 12 + 15 + 80 + 190 + 40 + 42 + 190 = 598 dims
  (vs 553 dims previously: +4 node stats, +20 per-node, +21 layer split costs)
"""

from typing import Dict, List, Optional, Tuple

import numpy as np

from config import (
    MAX_CHUNKS,
    MAX_GROUPS,
    MAX_NODES,
    BW_CONNECTED_THRESHOLD,
    BW_NORM_SCALE,
)

# ─────────────────────────────────────────────────────
# Block sizes (kept as module constants for easy import)
# ─────────────────────────────────────────────────────
_N_STATS       = 4          # mean, std, min, max
_NODE_FEATS    = 4          # compute_capacity, current_load, effective_capacity, degree
_LINK_FEATS    = 2          # bandwidth, latency
MODEL_FEAT_DIM  = 2          # cumulative_flops, activation_size per group
# Block 5: structural graph features.
# 11 features used (see _encode_topo_structural) + 4 reserved dims = 15.
# Replaces the old network-ID one-hot (which only had 15 entries for
# "5 sizes × 3 topologies" and caused memorisation, not generalisation).
TOPO_STRUCT_DIM = 15        # structural feature vector size for Block 5

NODE_STAT_DIM        = _N_STATS * _NODE_FEATS                # 16
LINK_STAT_DIM        = _N_STATS * _LINK_FEATS                # 8
TOPO_META_DIM        = 5                                     # num_nodes_norm, density, deg×3
MODEL_DIM            = MAX_GROUPS * MODEL_FEAT_DIM           # 12
PER_NODE_DIM         = MAX_NODES * _NODE_FEATS               # 80  (padded per-node feats)
ADJ_DIM              = MAX_NODES * (MAX_NODES - 1) // 2     # 190 (upper-triangle adjacency)
PATH_HUB_DIM         = MAX_NODES * 2                        # 40  (Block 8)
LAYER_SPLIT_COST_DIM = 21 * 2                                # 42  (Block 9: activation + flops per layer)
BOTTLENECK_BW_DIM    = MAX_NODES * (MAX_NODES - 1) // 2     # 190 (Block 10: pairwise min-path-BW)

# Block 11: previous action (normalised to [0,1] per component).
# Lets the agent condition on its last decision so it can learn to stay or
# relocate based on how much the network state has changed since last step.
# Layout matches ActionSpec.multi_discrete_nvec:
#   1 (num_groups) + MAX_GROUPS (vert_weights) + MAX_GROUPS (chunks)
#   + 1 (hub) + MAX_GROUPS*MAX_CHUNKS (assignment)
PREV_ACTION_DIM = 1 + MAX_GROUPS + MAX_GROUPS + 1 + MAX_GROUPS * MAX_CHUNKS   # 134


def state_dim(max_groups: int = MAX_GROUPS) -> int:
    """Return the fixed observation length (independent of topology size)."""
    return (
        NODE_STAT_DIM
        + LINK_STAT_DIM
        + TOPO_META_DIM
        + max_groups * MODEL_FEAT_DIM
        + TOPO_STRUCT_DIM
        + PER_NODE_DIM
        + ADJ_DIM
        + PATH_HUB_DIM
        + LAYER_SPLIT_COST_DIM   # Block 9: per-layer split costs
        + BOTTLENECK_BW_DIM      # Block 10: pairwise min-path-bandwidth
        + PREV_ACTION_DIM        # Block 11: previous action
    )



# ─────────────────────────────────────────────────────
# Individual encoders
# ─────────────────────────────────────────────────────

def _aggregate(arr: np.ndarray) -> np.ndarray:
    """Return [mean, std, min, max] of a 1-D array."""
    if len(arr) == 0:
        return np.zeros(4, dtype=np.float32)
    return np.array([arr.mean(), arr.std(), arr.min(), arr.max()], dtype=np.float32)


def encode_node_stats(
    node_profiles: List[Dict],
    link_profiles: Optional[Dict] = None,
) -> np.ndarray:
    """
    Aggregate node features into a topology-size-invariant vector.

    Per-node raw features: [compute_capacity, current_load, effective_capacity, degree]
    effective_capacity = compute_capacity * (1 - current_load): directly encodes
    available compute after accounting for background load, so the critic can
    condition per-load-state and reduce reward variance.
    Output: [mean, std, min, max] for each feature  →  shape (NODE_STAT_DIM,)
    """
    num_nodes = len(node_profiles)

    degrees = np.zeros(num_nodes, dtype=np.float32)
    if link_profiles is not None:
        bw  = np.asarray(link_profiles["bandwidth"], dtype=np.float32)
        adj = (bw > BW_CONNECTED_THRESHOLD).astype(np.float32)
        np.fill_diagonal(adj, 0.0)
        degrees = adj.sum(axis=1) / max(num_nodes, 1)

    comp = np.array([n["compute_capacity"] for n in node_profiles], dtype=np.float32)
    load = np.array([n["current_load"]     for n in node_profiles], dtype=np.float32)
    eff  = comp * (1.0 - load)   # effective_capacity

    return np.concatenate([
        _aggregate(comp),
        _aggregate(load),
        _aggregate(eff),
        _aggregate(degrees),
    ])


def encode_link_stats(link_profiles: Dict) -> np.ndarray:
    """
    Aggregate link features into a topology-size-invariant vector.

    Per-pair raw features: [bandwidth, latency]  (self-loops excluded)
    Output: [mean, std, min, max] for each feature  →  shape (LINK_STAT_DIM,)
    """
    bw  = np.asarray(link_profiles["bandwidth"], dtype=np.float32)
    lat = np.asarray(link_profiles["latency"],   dtype=np.float32)
    n   = bw.shape[0]

    mask     = ~np.eye(n, dtype=bool)
    # Normalise bandwidth to ≈[0, 1] using BW_NORM_SCALE (max expected MB/s).
    # This stabilises MLP gradients
    bw_vals  = np.where(np.isfinite(bw[mask]),  bw[mask],  0.0) / BW_NORM_SCALE
    lat_vals = np.where(np.isfinite(lat[mask]), lat[mask], 0.0) #not normalized as small latencies are set like 0.5ms in profiling.py 

    return np.concatenate([
        _aggregate(bw_vals),
        _aggregate(lat_vals),
    ])


def encode_topo_meta(
    node_profiles: List[Dict],
    link_profiles: Dict,
) -> np.ndarray:
    """
    Global topology metadata (all values normalised to [0, 1]):
      [num_nodes_norm, edge_density, mean_degree_norm,
       min_degree_norm, max_degree_norm]
    """
    n = len(node_profiles)
    bw  = np.asarray(link_profiles["bandwidth"], dtype=np.float32)
    adj = (bw > BW_CONNECTED_THRESHOLD).astype(np.float32)
    np.fill_diagonal(adj, 0.0)

    degree            = adj.sum(axis=1)
    max_possible_edges = max(n * (n - 1) / 2, 1.0)
    n_edges            = adj.sum() / 2.0

    return np.array([
        n / MAX_NODES,                          # relative network size
        n_edges / max_possible_edges,           # edge density
        degree.mean() / max(n - 1, 1),          # mean normalised degree
        degree.min()  / max(n - 1, 1),          # min normalised degree
        degree.max()  / max(n - 1, 1),          # max normalised degree
    ], dtype=np.float32)


def encode_model_features(
    layer_profiles: List[Dict],
    group_boundaries: Optional[List[int]] = None,
    max_groups: int = MAX_GROUPS,
) -> np.ndarray:
    """
    Aggregate model features per vertical group.

    Returns shape (max_groups, MODEL_FEAT_DIM) – same regardless of topology.
    """
    num_layers = len(layer_profiles)

    if group_boundaries is None:
        group_boundaries = np.linspace(0, num_layers, max_groups + 1, dtype=int).tolist()
    else:
        if group_boundaries[-1] != num_layers:
            group_boundaries = list(group_boundaries) + [num_layers]

    feats = np.zeros((max_groups, MODEL_FEAT_DIM), dtype=np.float32)
    for g in range(min(max_groups, len(group_boundaries) - 1)):
        start, end = group_boundaries[g], group_boundaries[g + 1]
        feats[g, 0] = sum(lp["flops"] for lp in layer_profiles[start:end])
        feats[g, 1] = max(
            (lp["activation_size"] for lp in layer_profiles[start:end]), default=0
        )
    return feats


def get_path_hub_info(
    node_profiles: List[Dict],
    link_profiles: Dict,
    graph=None,
    src_node: int = 0,
    dst_node: int = 0,
) -> Tuple[List[int], np.ndarray]:
    """
    Compute raw path/hub data without encoding into an observation vector.

    Shared logic for both state encoding (``encode_path_hub_features``) and
    diagnostic logging during training.

    Returns
    -------
    path_nodes     : sorted list of node IDs on the src→dst shortest path
                     (empty list if path is unreachable).
    hub_scores_norm: np.ndarray of shape (n,) – normalised hub score per node
                     (compute_capacity × sum-BW-to-path-nodes, ÷ max).
    """
    n = len(node_profiles)
    path_nodes: set = set()
    try:
        import networkx as nx
        if graph is not None and graph.number_of_nodes() > 0:
            G = graph
        else:
            bw = np.asarray(link_profiles["bandwidth"], dtype=np.float32)
            G = nx.Graph()
            for i in range(min(n, bw.shape[0])):
                G.add_node(i, weight=node_profiles[i].get("compute_capacity", 1.0))
            for i in range(min(n, bw.shape[0])):
                for j in range(i + 1, min(n, bw.shape[1])):
                    if bw[i][j] > BW_CONNECTED_THRESHOLD:
                        G.add_edge(i, j, weight=float(bw[i][j]))
        if G.has_node(src_node) and G.has_node(dst_node) and nx.has_path(G, src_node, dst_node):
            # weight=None → unweighted shortest path (fewest hops)
            sp = nx.shortest_path(G, src_node, dst_node, weight=None)
            path_nodes = set(sp)
    except Exception:
        path_nodes = set()

    bw_arr = np.asarray(link_profiles["bandwidth"], dtype=np.float32)
    hub_scores = np.zeros(n, dtype=np.float32)
    for i in range(min(n, bw_arr.shape[0])):
        cap = float(node_profiles[i].get("compute_capacity", 1.0))
        nbrs = [
            float(bw_arr[i][j])
            for j in path_nodes
            if j < bw_arr.shape[1] and i != j and bw_arr[i][j] > BW_CONNECTED_THRESHOLD
        ]
        hub_scores[i] = cap * (sum(nbrs) if nbrs else 0.0)

    max_score = hub_scores.max() if hub_scores.max() > 0 else 1.0
    return sorted(path_nodes), hub_scores / max_score


def encode_path_hub_features(
    node_profiles: List[Dict],
    link_profiles: Dict,
    max_nodes: int = MAX_NODES,
    graph=None,
    src_node: int = 0,
    dst_node: int = 0,
) -> np.ndarray:
    """
    Block 8: Per-node path-membership flag and hub-candidate score.

    For each node slot (zero-padded to MAX_NODES):
      [0] path_flag       – 1.0 if the node lies on the shortest path
                            between src_node and dst_node, else 0.0.
      [1] hub_score_norm  – DiSNet hub score (compute_capacity × sum_bw_to_path)
                            normalised by the maximum across all nodes, so
                            the agent can directly rank hub candidates.

    Shape: (MAX_NODES * 2,) = (PATH_HUB_DIM,)
    """
    path_nodes_list, hub_scores_norm = get_path_hub_info(
        node_profiles, link_profiles, graph, src_node, dst_node
    )
    path_set = set(path_nodes_list)
    n = len(node_profiles)
    out = np.zeros((max_nodes, 2), dtype=np.float32)
    for i in range(min(n, max_nodes)):
        out[i, 0] = 1.0 if i in path_set else 0.0
        out[i, 1] = hub_scores_norm[i] if i < len(hub_scores_norm) else 0.0
    return out.flatten()


def encode_per_node_features(
    node_profiles: List[Dict],
    link_profiles: Dict,
    max_nodes: int = MAX_NODES,
) -> np.ndarray:
    """
    Per-node feature vector, zero-padded to *max_nodes* slots.

    Each node slot contains:
      [compute_capacity_norm, current_load, effective_capacity_norm, degree_norm]
      - compute_capacity_norm  : capacity / max_capacity_in_network  → [0, 1]
      - current_load           : raw load value                       → [0, 1]
      - effective_capacity_norm: compute_capacity * (1 - load) / max_eff → [0, 1]
                                 directly encodes available compute right now,
                                 so the GNN can route work away from loaded nodes
                                 without learning the nonlinear load interaction.
      - degree_norm            : undirected degree / (max_nodes - 1) → [0, 1]

    Node slots beyond len(node_profiles) are zero-padded (indicating absence).

    Shape: (max_nodes * 4,) = (PER_NODE_DIM,)
    """
    n = len(node_profiles)
    bw  = np.asarray(link_profiles["bandwidth"], dtype=np.float32)
    adj = (bw > BW_CONNECTED_THRESHOLD).astype(np.float32)
    np.fill_diagonal(adj, 0.0)
    degrees = adj.sum(axis=1)  # shape (n,)

    comp = np.array([nd["compute_capacity"] for nd in node_profiles], dtype=np.float32)
    load = np.array([nd["current_load"]     for nd in node_profiles], dtype=np.float32)
    eff  = comp * (1.0 - load)   # effective_capacity

    max_comp   = comp.max() if comp.max() > 0 else 1.0
    max_eff    = eff.max()  if eff.max()  > 0 else 1.0
    max_degree = max(max_nodes - 1, 1)

    out = np.zeros((max_nodes, 4), dtype=np.float32)
    for i in range(min(n, max_nodes)):
        out[i, 0] = comp[i] / max_comp      # compute capacity (normalised)
        out[i, 1] = load[i]                 # current load (already [0,1])
        out[i, 2] = eff[i]  / max_eff       # effective capacity (normalised)
        out[i, 3] = degrees[i] / max_degree # degree (normalised)

    return out.flatten()   # shape (max_nodes * 4,)


def encode_adjacency(
    link_profiles: Dict,
    max_nodes: int = MAX_NODES,
) -> np.ndarray:
    """
    Binary adjacency upper triangle, zero-padded to *max_nodes* × *max_nodes*.

    The agent needs to know which concrete node IDs are connected so it can
    learn to assign workers that are reachable from the chosen hub.

    Encoding:
      - 1.0  if the edge (i, j) exists  (bandwidth > BW_CONNECTED_THRESHOLD)
      - 0.0  if no edge or padding slot

    Only the upper triangle (i < j) is stored to avoid redundancy.

    Shape: (max_nodes * (max_nodes - 1) // 2,) = (ADJ_DIM,)
    """
    bw  = np.asarray(link_profiles["bandwidth"], dtype=np.float32)
    n   = bw.shape[0]
    adj = (bw > BW_CONNECTED_THRESHOLD).astype(np.float32)
    np.fill_diagonal(adj, 0.0)

    # Embed into MAX_NODES × MAX_NODES padded matrix
    padded = np.zeros((max_nodes, max_nodes), dtype=np.float32)
    actual = min(n, max_nodes)
    padded[:actual, :actual] = adj[:actual, :actual]

    # Extract upper triangle (indices where i < j)
    rows, cols = np.triu_indices(max_nodes, k=1)
    return padded[rows, cols]  # shape (ADJ_DIM,)


# ─────────────────────────────────────────────────────
# Block 5: Structural graph features
# ─────────────────────────────────────────────────────

def _encode_topo_structural(
    node_profiles: List[Dict],
    link_profiles: Dict,
    max_dims: int = TOPO_STRUCT_DIM,
    graph=None,
) -> np.ndarray:
    """
    Topology-structural features that generalise across graph sizes and instances.

    These replace the old network-ID one-hot encoding, which caused the policy to
    memorise specific training graph IDs rather than learning transferable heuristics.

    Features (up to max_dims=15 dims):
      0  mean_clustering_coeff
      1  std_clustering_coeff
      2  transitivity (global clustering coefficient)
      3  degree_assortativity mapped from [-1,1] → [0,1]
      4  avg_shortest_path_length / num_nodes
      5  diameter / MAX_NODES
      6  max_degree / (num_nodes - 1)
      7  min_degree / (num_nodes - 1)
      8  degree_std  / (num_nodes - 1)
      9  triangle_density  (triangles / max_possible_triangles)
     10  algebraic_connectivity / max_degree   (Fiedler value, connectivity measure)
     11-14: zeros reserved for future features

    All values are in [0, 1].  Exceptions (disconnected graph, n<2) produce zeros.
    """
    out = np.zeros(max_dims, dtype=np.float32)
    try:
        import networkx as nx

        G = graph
        if G is None or G.number_of_nodes() == 0:
            bw = np.asarray(link_profiles["bandwidth"], dtype=np.float32)
            n_bw = bw.shape[0]
            G = nx.Graph()
            for i in range(n_bw):
                G.add_node(i)
            for i in range(n_bw):
                for j in range(i + 1, n_bw):
                    if bw[i][j] > BW_CONNECTED_THRESHOLD:
                        G.add_edge(i, j)

        n = G.number_of_nodes()
        if n < 2:
            return out

        degrees = [d for _, d in G.degree()]
        max_deg = max(degrees) if degrees else 1

        # 0-1: clustering coefficients
        clust_vals = list(nx.clustering(G).values())
        out[0] = float(np.mean(clust_vals))
        out[1] = float(np.std(clust_vals))

        # 2: transitivity
        out[2] = float(nx.transitivity(G))

        # 3: degree assortativity, normalised to [0, 1].
        # nx returns float('nan') (not an exception) when all degrees are equal
        # (zero variance), so we must check isfinite rather than rely on try/except.
        try:
            _assort = nx.degree_assortativity_coefficient(G)
            out[3] = float((_assort + 1.0) / 2.0) if np.isfinite(_assort) else 0.5
        except Exception:
            out[3] = 0.5

        # 4: avg shortest path length (normalised)
        try:
            out[4] = float(nx.average_shortest_path_length(G)) / max(n, 1)
        except Exception:
            out[4] = 1.0   # disconnected – worst case

        # 5: diameter (normalised)
        try:
            out[5] = float(nx.diameter(G)) / MAX_NODES
        except Exception:
            out[5] = 1.0

        # 6-8: degree stats
        norm = max(n - 1, 1)
        out[6] = float(max(degrees)) / norm
        out[7] = float(min(degrees)) / norm
        out[8] = float(np.std(degrees)) / norm

        # 9: triangle density
        triangles = sum(nx.triangles(G).values()) // 3
        max_tri = max(n * (n - 1) * (n - 2) // 6, 1)
        out[9] = float(triangles) / max_tri

        # 10: algebraic connectivity (Fiedler) normalised by max degree
        try:
            _alg = nx.algebraic_connectivity(G)
            out[10] = float(_alg) / max(max_deg, 1) if np.isfinite(_alg) else 0.0
        except Exception:
            out[10] = 0.0

        # 11-14: reserved (zeros)

    except Exception:
        pass   # return zero vector on any unexpected failure

    # Belt-and-suspenders: replace any remaining NaN/Inf that slipped through
    # (e.g. from NetworkX returning silent NaN on degenerate graphs) with 0.
    return np.nan_to_num(out, nan=0.0, posinf=1.0, neginf=0.0)


def encode_layer_split_costs(layer_profiles: List[Dict]) -> np.ndarray:
    """
    Block 9: Per-layer [activation_size_norm, cumulative_flops_fraction].

    activation_size_norm: transfer cost if a group boundary is placed after
      layer i — low after MaxPool (cheap), high after Conv (expensive).

    cumulative_flops_fraction: fraction of total VGG-16 FLOPs completed after
      layer i.  Tells the agent how compute-heavy each group segment is so it
      can allocate parallel chunks proportionally to group workload.
      Example: layers 0-4 = 51% of FLOPs → group 1 deserves ~half the workers.

    Shape: (LAYER_SPLIT_COST_DIM,) = (42,)  [21 layers × 2 features]
    """
    costs = np.array(
        [float(lp.get("activation_size", 0)) for lp in layer_profiles],
        dtype=np.float32,
    )
    max_cost = costs.max() if costs.max() > 0 else 1.0
    act_norm = costs / max_cost

    flops = np.array(
        [float(lp.get("flops", 0)) for lp in layer_profiles],
        dtype=np.float32,
    )
    total_flops = flops.sum() if flops.sum() > 0 else 1.0
    cumul_flops = np.cumsum(flops) / total_flops   # fraction in [0, 1]

    return np.stack([act_norm, cumul_flops], axis=1).flatten().astype(np.float32)


def encode_bottleneck_bw(
    link_profiles: Dict,
    max_nodes: int = MAX_NODES,
) -> np.ndarray:
    """
    Block 10: Pairwise min-path-bandwidth upper triangle.

    Entry (i, j) = minimum bandwidth along the shortest path between nodes
    i and j, normalised by BW_NORM_SCALE.  Uses the same upper-triangle
    layout as Block 7 (adjacency), so the agent can directly compare
    connectivity and bandwidth risk for each worker pair.

    A low value (e.g. 0.08 for a 16 Mbit/s bottleneck) tells the agent:
    "placing nodes i and j on opposite sides of a group boundary will cause
    catastrophic feature-map transfer times."

    Shape: (MAX_NODES*(MAX_NODES-1)//2,) = (BOTTLENECK_BW_DIM,) = (190,)
    """
    import networkx as nx

    bw  = np.asarray(link_profiles["bandwidth"], dtype=np.float32)
    n   = bw.shape[0]

    # Build weighted graph (weight = bandwidth)
    G = nx.Graph()
    for i in range(n):
        G.add_node(i)
    for i in range(n):
        for j in range(i + 1, n):
            if bw[i, j] > BW_CONNECTED_THRESHOLD:
                G.add_edge(i, j, weight=float(bw[i, j]))

    # For each pair, find max-bandwidth path (maximise minimum edge weight)
    # networkx.maximum_spanning_tree gives the path that maximises min edge BW
    padded = np.zeros((max_nodes, max_nodes), dtype=np.float32)
    for i in range(min(n, max_nodes)):
        for j in range(i + 1, min(n, max_nodes)):
            try:
                # Shortest path weighted by inverse BW → bottleneck = min BW on path
                path = nx.shortest_path(G, i, j, weight=None)  # fewest hops
                min_bw = min(
                    bw[path[k], path[k + 1]] for k in range(len(path) - 1)
                ) if len(path) > 1 else bw[i, j]
                padded[i, j] = float(min_bw) / BW_NORM_SCALE
            except (nx.NetworkXNoPath, nx.NodeNotFound):
                padded[i, j] = 0.0  # unreachable → worst case

    rows, cols = np.triu_indices(max_nodes, k=1)
    return padded[rows, cols].astype(np.float32)


# ─────────────────────────────────────────────────────
# Full state encoder
# ─────────────────────────────────────────────────────

def encode_state(
    node_profiles: List[Dict],
    link_profiles: Dict,
    layer_profiles: List[Dict],
    group_boundaries: Optional[List[int]] = None,
    max_groups: int = MAX_GROUPS,
    normalize: bool = True,
    network_id: Optional[int] = None,
    # max_nodes is accepted but ignored – retained for call-site compatibility
    max_nodes: Optional[int] = None,
    # Graph and routing context for Block 8
    graph=None,
    src_node: int = 0,
    dst_node: int = 0,
    # Block 11: previous action (normalised floats in [0,1], length PREV_ACTION_DIM)
    prev_action: Optional[np.ndarray] = None,
) -> np.ndarray:
    """
    Build the fixed-size state vector (342 dims by default).

    Combines topology-agnostic aggregate statistics (Blocks 1–5) with
    topology-specific per-node features, adjacency (Blocks 6–7), and
    path/hub-candidate features (Block 8) so that the agent can both
    generalise across topology sizes AND make informed decisions about
    which concrete node IDs to select.

    Returns
    -------
    np.ndarray of shape (state_dim(max_groups),)  [default: 342]
    """
    _max_n = max_nodes if max_nodes is not None else MAX_NODES

    # ── Blocks 1–4: aggregate statistics ──
    node_stats  = encode_node_stats(node_profiles, link_profiles)
    link_stats  = encode_link_stats(link_profiles)
    topo_meta   = encode_topo_meta(node_profiles, link_profiles)
    model_feats = encode_model_features(layer_profiles, group_boundaries, max_groups).flatten()

    if normalize:
        node_stats  = _zscore(node_stats)
        link_stats  = _zscore(link_stats)
        model_feats = _zscore(model_feats)
        # topo_meta is already normalised to [0,1] – skip z-score

    # ── Block 5: topology structural features (replaces network-ID one-hot) ──
    # The old one-hot caused the policy to memorise specific training graph IDs
    # rather than learning transferable heuristics.  Structural features
    # (clustering, assortativity, path lengths, …) describe the *shape* of the
    # graph in a way that generalises across topology sizes and instances.
    # network_id is accepted in the signature for backward compatibility but ignored.
    net_id_feats = _encode_topo_structural(
        node_profiles, link_profiles, TOPO_STRUCT_DIM, graph=graph
    )

    # ── Block 6: per-node padded features ──
    # Each slot: [compute_capacity_norm, current_load, degree_norm]
    # Allows the agent to look up the actual profile of each candidate node.
    per_node = encode_per_node_features(node_profiles, link_profiles, _max_n)

    # ── Block 7: adjacency upper triangle (padded) ──
    # Tells the agent which pairs of nodes are directly connected so it can
    # avoid assigning workers that are not reachable from the chosen hub.
    adj_feats = encode_adjacency(link_profiles, _max_n)

    # ── Block 8: path membership + hub-candidate score (padded) ──
    # Tells the agent which nodes are on the src→dst shortest path and
    # which nodes are the best hubs (high compute × high BW to path).
    path_hub = encode_path_hub_features(
        node_profiles, link_profiles, _max_n,
        graph=graph, src_node=src_node, dst_node=dst_node,
    )

    # ── Block 9: per-layer split costs ──
    # Normalised activation size at each of the 21 VGG-16 layer boundaries.
    # Teaches the agent to prefer splitting after MaxPool layers where the
    # feature map is smallest (cheap inter-group transfer).
    split_costs = encode_layer_split_costs(layer_profiles)

    # ── Block 10: pairwise min-path-bandwidth ──
    # Upper-triangle matrix (same layout as Block 7 adjacency).
    # Low values directly identify worker pairs that are risky to place on
    # opposite sides of a group boundary due to bandwidth-bottleneck paths.
    bottleneck_bw = encode_bottleneck_bw(link_profiles, _max_n)

    # ── Block 11: previous action ──
    # Normalised action vector from the previous MDP step so the agent can
    # condition on its last decision (stay vs. relocate).
    if prev_action is not None:
        prev_act = np.asarray(prev_action, dtype=np.float32).ravel()
        if len(prev_act) < PREV_ACTION_DIM:
            prev_act = np.pad(prev_act, (0, PREV_ACTION_DIM - len(prev_act)))
        else:
            prev_act = prev_act[:PREV_ACTION_DIM]
    else:
        prev_act = np.zeros(PREV_ACTION_DIM, dtype=np.float32)

    return np.concatenate([
        node_stats,
        link_stats,
        topo_meta,
        model_feats,
        net_id_feats,
        per_node,
        adj_feats,
        path_hub,
        split_costs,
        bottleneck_bw,
        prev_act,
    ]).astype(np.float32)


# ─────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────

def _zscore(arr: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    mu, std = arr.mean(), arr.std()
    return arr - mu if std < eps else (arr - mu) / std
