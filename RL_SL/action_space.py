"""
action_space.py – Discrete structured action space for split-inference optimisation.

Architecture: **One Global Orchestrator Hub + Horizontal & Vertical Splitting**

The agent makes 4 types of decisions:

1. **Vertical split** – ``MAX_GROUPS`` weight values ∈ {0, …, N_VERT_WEIGHTS-1},
   normalised proportionally into layer counts summing to ``NUM_LAYERS``.
   At least ``MIN_GROUPS`` groups are guaranteed to be active (hard constraint).
2. **Horizontal split** – ``MAX_GROUPS`` chunk counts, each ∈ {1, …, MAX_CHUNKS}.
3. **Hub selection** – 1 node ID ∈ {0, …, num_nodes-1} for the global
   orchestrator through which all inter-group data flows.
4. **Node assignment** – ``MAX_GROUPS × MAX_CHUNKS`` node IDs,
   each ∈ {0, …, num_nodes-1}, one per chunk per group.

Star topology:  all RECV/SEND goes hub ↔ workers.

Also provides:
  • ``compute_connectivity_penalty`` for shaped reward
  • ``sample_random_action`` for baselines
"""

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np

from config import NUM_LAYERS, NUM_NODES, MAX_GROUPS, MAX_CHUNKS, N_VERT_WEIGHTS, MIN_GROUPS


# ─────────────────────────────────────────────────
# Action specification
# ─────────────────────────────────────────────────

@dataclass
class ActionSpec:
    """
    Describes the multi-dimensional discrete action produced by the agent.

    Attributes
    ----------
    num_layers : int
        Total layers in the target DNN.
    max_groups : int
        Maximum allowed vertical groups.
    max_chunks : int
        Maximum horizontal chunks per group.
    num_nodes : int
        Number of IoT / edge nodes.
    """
    num_layers: int = NUM_LAYERS
    max_groups: int = MAX_GROUPS
    max_chunks: int = MAX_CHUNKS
    num_nodes: int = NUM_NODES

    # ── Derived dimensions ──────────────────────

    @property
    def vertical_dim(self) -> int:
        """Number of categorical decisions for vertical split."""
        return self.max_groups

    @property
    def horizontal_dim(self) -> int:
        """Number of categorical decisions for horizontal split."""
        return self.max_groups

    @property
    def hub_dim(self) -> int:
        """Number of categorical decisions for hub selection (always 1)."""
        return 1

    @property
    def assignment_dim(self) -> int:
        """Number of categorical decisions for node assignment."""
        return self.max_groups * self.max_chunks

    @property
    def total_dim(self) -> int:
        """Total number of independent categorical decisions."""
        return self.vertical_dim + self.horizontal_dim + self.hub_dim + self.assignment_dim

    # ── Per-head option counts ──────────────────

    @property
    def vertical_nvec(self) -> int:
        """Number of categories per vertical-split decision."""
        return N_VERT_WEIGHTS

    @property
    def horizontal_nvec(self) -> int:
        """Number of categories per horizontal-split decision."""
        return self.max_chunks

    @property
    def hub_nvec(self) -> int:
        """Number of categories for hub selection."""
        return self.num_nodes

    @property
    def assignment_nvec(self) -> int:
        """Number of categories per assignment decision."""
        return self.num_nodes

    @property
    def multi_discrete_nvec(self) -> List[int]:
        """``nvec`` array for ``gymnasium.spaces.MultiDiscrete``."""
        vert = [self.vertical_nvec] * self.vertical_dim
        horiz = [self.horizontal_nvec] * self.horizontal_dim
        hub = [self.hub_nvec] * self.hub_dim
        assign = [self.assignment_nvec] * self.assignment_dim
        return vert + horiz + hub + assign


# Global default spec
DEFAULT_SPEC = ActionSpec()


# ─────────────────────────────────────────────────
# Action decoding
# ─────────────────────────────────────────────────

def decode_vertical_split(
    raw: np.ndarray,
    num_layers: int = NUM_LAYERS,
    min_active_groups: int = MIN_GROUPS,
) -> List[int]:
    """
    Convert discrete weight indices into a valid vertical split.

    **Hard constraint:** at least ``min_active_groups`` groups will
    receive ≥ 1 layer.  This guarantees the model is always partitioned
    into multiple segments.

    Parameters
    ----------
    raw : np.ndarray of shape (max_groups,)
        Integer weights ∈ {0, …, N_VERT_WEIGHTS-1}.
    num_layers : int
        Total layers to distribute.
    min_active_groups : int
        Minimum number of groups that must have ≥ 1 layer.

    Returns
    -------
    group_sizes : list[int]
        Layer counts per group, summing to ``num_layers``.
    """
    n = len(raw)
    min_active = min(min_active_groups, n, num_layers)
    weights = raw.astype(float)

    # Ensure the first `min_active` groups have non-zero weight
    for i in range(min_active):
        weights[i] = max(weights[i], 1.0)

    total = weights.sum()
    if total == 0:
        total = 1.0

    props = weights / total
    sizes = np.round(props * num_layers).astype(int)
    sizes = np.maximum(sizes, 0)

    # Enforce: first `min_active` groups must have ≥ 1 layer
    for i in range(min_active):
        if sizes[i] == 0:
            sizes[i] = 1

    # Fix rounding so total == num_layers
    diff = num_layers - sizes.sum()
    if diff > 0:
        idx = np.argmax(sizes)
        sizes[idx] += diff
    elif diff < 0:
        sorted_idx = np.argsort(-sizes)
        for si in sorted_idx:
            if diff == 0:
                break
            min_allowed = 1 if si < min_active else 0
            removable = sizes[si] - min_allowed
            remove = min(removable, -diff)
            sizes[si] -= remove
            diff += remove

    return sizes.tolist()


def decode_horizontal_split(
    raw: np.ndarray,
    max_chunks: int = MAX_CHUNKS,
    min_chunks: int = 2,
) -> List[int]:
    """
    Convert discrete indices into chunk counts.

    Parameters
    ----------
    raw : np.ndarray of shape (max_groups,)
        Indices ∈ {0, …, max_chunks-1}.
    min_chunks : int
        Minimum chunks per group (default 2) to ensure horizontal
        splitting actually happens.  The agent learns the optimal
        count above this floor.

    Returns
    -------
    chunks_per_group : list[int]   each ∈ [min_chunks, max_chunks]
    """
    chunks = (raw + 1).astype(int)
    chunks = np.clip(chunks, min_chunks, max_chunks)
    return chunks.tolist()


def decode_hub_selection(
    raw: np.ndarray,
    num_nodes: int = NUM_NODES,
) -> int:
    """
    Select the global orchestrator hub node.

    Parameters
    ----------
    raw : np.ndarray of shape (1,)
        Index ∈ {0, …, num_nodes-1}.

    Returns
    -------
    hub_node : int
    """
    return int(raw[0]) % num_nodes


def decode_node_assignment(
    raw: np.ndarray,
    chunks_per_group: List[int],
    num_nodes: int = NUM_NODES,
    max_groups: int = MAX_GROUPS,
    max_chunks: int = MAX_CHUNKS,
    hub_node: Optional[int] = None,
    adjacency: Optional[np.ndarray] = None,
) -> List[List[int]]:
    """
    Convert discrete node indices into nested assignment lists.

    **Hard constraints**:

    1. Each chunk within a group is assigned to a *distinct* node –
       mirroring DiSNet, which sends each horizontal partition to a
       physically different device.
    2. Every worker (non-hub) node must be **connected** to the hub
       in the adjacency graph.  If the agent selects a disconnected
       node, it is remapped to the nearest connected alternative.

    Remapping priority: hub-connected nodes first, then any remaining
    node (round-robin).

    Parameters
    ----------
    raw : np.ndarray of shape (max_groups * max_chunks,)
        Node IDs ∈ {0, …, num_nodes-1}.
    hub_node : int, optional
        If provided (together with *adjacency*), enforce connectivity.
    adjacency : ndarray (num_nodes, num_nodes), optional
        Binary connectivity matrix (1.0 = connected).

    Returns
    -------
    assignment : list[list[int]]
        ``assignment[g][c]`` = node ID for group *g*, chunk *c*.
        All node IDs within a group are guaranteed to be distinct
        (as long as n_chunks ≤ num_nodes).
    """
    raw = raw.reshape(max_groups, max_chunks)

    # Pre-compute set of nodes connected to the hub (for remapping)
    connected: Optional[List[int]] = None
    if hub_node is not None and adjacency is not None:
        connected = sorted(
            i for i in range(num_nodes)
            if adjacency[hub_node][i] > 0.5 or i == hub_node
        )

    assignment: List[List[int]] = []
    for g in range(max_groups):
        row: List[int] = []
        used: set = set()
        n_c = chunks_per_group[g] if g < len(chunks_per_group) else 0
        for c in range(n_c):
            node_id = int(raw[g, c]) % num_nodes

            # ── Connectivity constraint: remap to hub-connected node ──
            if connected is not None and node_id not in connected:
                # Pick the first connected node not yet used in this group
                remapped = False
                for cn in connected:
                    if cn not in used:
                        node_id = cn
                        remapped = True
                        break
                if not remapped:
                    # All connected nodes used; fall back to any node
                    pass

            # ── Distinct-node constraint ──
            if node_id in used and len(used) < num_nodes:
                # Prefer connected nodes first
                if connected is not None:
                    found = False
                    for cn in connected:
                        if cn not in used:
                            node_id = cn
                            found = True
                            break
                    if not found:
                        # All connected nodes used; fall back to round-robin
                        while node_id in used and len(used) < num_nodes:
                            node_id = (node_id + 1) % num_nodes
                else:
                    while node_id in used and len(used) < num_nodes:
                        node_id = (node_id + 1) % num_nodes

            used.add(node_id)
            row.append(node_id)
        assignment.append(row)
    return assignment


def decode_action(
    raw_action: np.ndarray,
    spec: ActionSpec = DEFAULT_SPEC,
    adjacency: Optional[np.ndarray] = None,
) -> Dict:
    """
    Decode a flat discrete action vector into a structured split plan.

    Parameters
    ----------
    raw_action : np.ndarray of int, shape (total_dim,)
    adjacency : ndarray (num_nodes, num_nodes), optional
        Binary connectivity matrix.  When provided, worker nodes are
        constrained to be connected to the hub.

    Returns
    -------
    dict with ``group_sizes``, ``chunks``, ``hub_node``, ``assignment``.
    """
    v_end = spec.vertical_dim
    h_end = v_end + spec.horizontal_dim
    hub_end = h_end + spec.hub_dim

    raw_v = raw_action[:v_end]
    raw_h = raw_action[v_end:h_end]
    raw_hub = raw_action[h_end:hub_end]
    raw_a = raw_action[hub_end:]

    from config import MIN_CHUNKS_PER_GROUP
    group_sizes = decode_vertical_split(raw_v, spec.num_layers)
    chunks = decode_horizontal_split(raw_h, spec.max_chunks,
                                     min_chunks=MIN_CHUNKS_PER_GROUP)
    hub_node = decode_hub_selection(raw_hub, spec.num_nodes)
    assignment = decode_node_assignment(
        raw_a, chunks, spec.num_nodes, spec.max_groups, spec.max_chunks,
        hub_node=hub_node, adjacency=adjacency,
    )

    return {
        "group_sizes": group_sizes,
        "chunks": chunks,
        "hub_node": hub_node,
        "assignment": assignment,
    }


# ─────────────────────────────────────────────────
# Connectivity penalty (shaped reward – star topology)
# ─────────────────────────────────────────────────

def compute_connectivity_penalty(
    group_sizes: List[int],
    chunks: List[int],
    hub_node: int,
    assignment: List[List[int]],
    adjacency: np.ndarray,
) -> float:
    """
    Penalty for hub–worker pairs that are disconnected.

    In the star topology every inter-group and intra-group transfer
    passes through the global hub, so the hub must be connected to
    each active worker.

    Penalises:
      • Each active chunk whose node ≠ hub *and* is not a neighbour
        of the hub.  Cost = 1.0 per disconnected pair.

    Parameters
    ----------
    group_sizes : list[int]
    chunks : list[int]
    hub_node : int
    assignment : list[list[int]]
    adjacency : (num_nodes, num_nodes) float array, 1.0 = connected.

    Returns
    -------
    float – total penalty (≥ 0).
    """
    penalty = 0.0
    for g in range(len(group_sizes)):
        if group_sizes[g] == 0:
            continue
        if g >= len(assignment) or len(assignment[g]) == 0:
            continue
        n_c = chunks[g] if g < len(chunks) else 1
        for c in range(min(n_c, len(assignment[g]))):
            worker = assignment[g][c]
            if worker != hub_node and adjacency[hub_node][worker] < 0.5:
                penalty += 1.0
    return penalty


# ─────────────────────────────────────────────────
# Random baseline
# ─────────────────────────────────────────────────

def sample_random_action(spec: ActionSpec = DEFAULT_SPEC) -> np.ndarray:
    """Sample a uniformly random discrete action vector."""
    nvec = spec.multi_discrete_nvec
    return np.array([np.random.randint(n) for n in nvec], dtype=np.int64)


# ─────────────────────────────────────────────────
# Quick smoke test
# ─────────────────────────────────────────────────
if __name__ == "__main__":
    spec = ActionSpec(num_nodes=10, max_chunks=10)
    print(f"total_dim = {spec.total_dim}")
    print(f"nvec lengths: vert={spec.vertical_dim}×{spec.vertical_nvec}  "
          f"horiz={spec.horizontal_dim}×{spec.horizontal_nvec}  "
          f"hub={spec.hub_dim}×{spec.hub_nvec}  "
          f"assign={spec.assignment_dim}×{spec.assignment_nvec}")

    act = sample_random_action(spec)
    decoded = decode_action(act, spec)
    print(f"group_sizes = {decoded['group_sizes']}  (sum={sum(decoded['group_sizes'])})")
    print(f"chunks = {decoded['chunks']}")
    print(f"hub_node = {decoded['hub_node']}")
    print(f"assignment = {decoded['assignment']}")

    # Connectivity penalty with a dummy adjacency
    adj = np.zeros((10, 10))
    np.fill_diagonal(adj, 1.0)
    adj[0, 1] = adj[1, 0] = 1.0
    adj[1, 2] = adj[2, 1] = 1.0
    pen = compute_connectivity_penalty(
        decoded["group_sizes"], decoded["chunks"],
        decoded["hub_node"], decoded["assignment"], adj,
    )
    print(f"connectivity penalty = {pen}")
