"""
environment.py – Gymnasium environment for split-inference optimisation.

``SplitEnv`` is a **one-step (contextual-bandit)** environment:
  1. ``reset()`` samples a new system state (randomised node loads, link
     conditions, etc.) and returns the encoded observation.
  2. ``step(action)`` decodes the action into a split plan, estimates
     latency, and returns  ``(obs, reward, terminated=True, truncated=False, info)``.

Because every episode has exactly one decision, the discount factor γ
should be set to 1.0 and GAE λ is irrelevant.
"""

from typing import Any, Dict, List, Optional, Tuple

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from config import (
    ALPHA,
    MAX_CHUNKS,
    MAX_GROUPS,
    NUM_LAYERS,
    NUM_NODES,
    SEED,
    CONNECTIVITY_PENALTY_BETA,
    BW_CONNECTED_THRESHOLD,
    MIN_DISTINCT_NODES,
    SINGLE_NODE_PENALTY,
    WORKER_DIVERSITY_PENALTY,
    NODE_UTIL_BONUS,
    VSPLIT_BONUS,
    MAX_LAYERS_PER_NODE,
    MEMORY_OVERLOAD_PENALTY,
    MAX_NODES,
)
# Curriculum annealing defaults (overridden by train.py via env.connectivity_penalty_beta)
from config import CONN_PENALTY_START as _CONN_PENALTY_START
from action_space import ActionSpec, decode_action, compute_connectivity_penalty
from reward import compute_reward
from state_encoder import encode_state, state_dim, get_path_hub_info
from profiling import (
    load_layer_profiles,
)
from utils import setup_logging

logger = setup_logging("environment")


class SplitEnv(gym.Env):
    """
    Gymnasium environment for RL-based split-inference placement.

    Observation
    -----------
    Flat float32 vector encoding node features, edge features, and
    per-group model features (see ``state_encoder.py``).

    Action
    ------
    Continuous vector of size ``ActionSpec.total_dim`` that is decoded
    into (vertical split, horizontal split, node assignment).

    Reward
    ------
    ``-alpha * estimated_latency``  (higher is better).
    """

    metadata = {"render_modes": ["human"]} # No rendering implemented, but gym requires this field for compatibility. 

    def __init__(
        self,
        num_nodes: int = NUM_NODES,
        max_groups: int = MAX_GROUPS,
        max_chunks: int = MAX_CHUNKS,
        alpha: float = ALPHA,
        use_offline_profiles: bool = True,
        seed: Optional[int] = SEED,
        inject_node_profiles: Optional[list] = None,
        inject_link_profiles: Optional[dict] = None,
        network_id: Optional[int] = None,
    ):
        """
        network_id is encoded in the observation so the agent can learn
        per-topology strategies (0-3 for DiSNet graphs).
        """
        super().__init__()

        self.num_nodes = num_nodes
        self.max_groups = max_groups
        self.alpha = alpha
        self.use_offline = use_offline_profiles

        # Injected profiles (e.g. from DiSNet graph) override synthetic/offline
        self._inject_node_profiles = inject_node_profiles
        self._inject_link_profiles = inject_link_profiles
        self._network_id = network_id
        # Graph-level state (set by reset; used for path/hub-candidate features)
        self._graph = None
        self._src_node: int = 0
        self._dst_node: int = 0
        # Path/hub cache (set by reset; included in step() info for logging)
        self._path_nodes: List[int] = []
        self._hub_scores_norm: np.ndarray = np.array([], dtype=np.float32)

        # ActionSpec uses MAX_CHUNKS and MAX_NODES (global ceilings) so one
        # trained model works across all topology sizes.  At decode time,
        # node IDs are clamped to the actual num_nodes range via % num_nodes.
        # Using MAX_NODES here ensures hub/assignment heads always have the
        # same shape regardless of which topology size is loaded first.
        from config import MAX_NODES as _MAX_NODES
        self.spec_action = ActionSpec(
            num_layers=NUM_LAYERS,
            max_groups=max_groups,
            max_chunks=MAX_CHUNKS,   # global ceiling
            num_nodes=_MAX_NODES,    # global ceiling (not per-env num_nodes)
        )

        # ── Observation space: fixed size via aggregate statistics ──
        # state_dim() is independent of node count (aggregate encoder).
        obs_dim = state_dim(max_groups)
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(obs_dim,), dtype=np.float32
        )
        # Discrete action (MultiDiscrete)
        self.action_space = spaces.MultiDiscrete(
            self.spec_action.multi_discrete_nvec
        )

        # ── Layer profiles: built from MODEL_CFG + LAYER_FWD_MS in config.py ──
        # No separate profiling step or JSON file is required.
        self.layer_profiles = None
        self.node_profiles = None
        self.link_profiles = None

        if self.use_offline:
            self.layer_profiles = load_layer_profiles()
            logger.info("Loaded offline layer profiles (%d layers).",
                        len(self.layer_profiles))

        # Seed
        if seed is not None:
            self._np_random = np.random.default_rng(seed)
        else:
            self._np_random = np.random.default_rng()

        # Curriculum connectivity penalty — updated externally by train.py
        self.connectivity_penalty_beta: float = _CONN_PENALTY_START

        # State cache
        self._current_obs: Optional[np.ndarray] = None
        # Adjacency (binary connectivity matrix) – computed in reset()
        self._adjacency: Optional[np.ndarray] = None

    # ─────────────────────────────────────────
    # Gym API
    # ─────────────────────────────────────────

    def reset(
        self,
        *,
        seed: Optional[int] = None,
        options: Optional[Dict[str, Any]] = None,
    ) -> Tuple[np.ndarray, Dict]:
        """
        Sample a new system context and return the observation.

        Each reset randomises node loads and optionally link conditions
        to expose the agent to diverse scenarios.
        """
        super().reset(seed=seed)
        if seed is not None:
            self._np_random = np.random.default_rng(seed)

        # ── Refresh node & link profiles ──
        # Always randomise load; optionally re-randomise topology
        self.node_profiles = self._sample_node_profiles()
        if self._inject_link_profiles is None:
            raise RuntimeError(
                "No link profiles injected. Pass inject_link_profiles from "
                "generate_profiles_from_disnet_graph()."
            )
        self.link_profiles = self._inject_link_profiles

        # ── (Re-)build NetworkX graph for path/hub-candidate features ──
        self._graph = self._build_nx_graph()
        n = self.num_nodes
        self._src_node = int(self._np_random.integers(0, n))
        self._dst_node = int(self._np_random.integers(0, n))
        if self._dst_node == self._src_node:
            self._dst_node = (self._src_node + 1) % n

        # Compute and cache path/hub info for this episode
        self._path_nodes, self._hub_scores_norm = get_path_hub_info(
            self.node_profiles, self.link_profiles,
            graph=self._graph, src_node=self._src_node, dst_node=self._dst_node,
        )

        # Layer profiles: use offline or synthetic
        if self.layer_profiles is None:
            self.layer_profiles = self._synthetic_layer_profiles()

        # Compute binary adjacency matrix from link bandwidth
        bw = np.array(self.link_profiles["bandwidth"])
        self._adjacency = (bw > BW_CONNECTED_THRESHOLD).astype(np.float32)
        np.fill_diagonal(self._adjacency, 1.0)

        self._current_obs = encode_state(
            self.node_profiles,
            self.link_profiles,
            self.layer_profiles,
            max_groups=self.max_groups,
            network_id=self._network_id,
            graph=self._graph,
            src_node=self._src_node,
            dst_node=self._dst_node,
        )

        return self._current_obs, {}

    def step(
        self, action: np.ndarray
    ) -> Tuple[np.ndarray, float, bool, bool, Dict]:
        """
        Execute the split-placement action and return reward.

        This is a **one-step episode** – always returns ``terminated=True``.
        """
        action = np.asarray(action, dtype=np.int64)

        # Build a decode-time spec with the actual node count so that hub
        # and assignment IDs are clamped to the real topology range.
        # (self.spec_action uses MAX_NODES for consistent checkpoint shapes.)
        from dataclasses import replace as _dc_replace
        decode_spec = _dc_replace(self.spec_action, num_nodes=self.num_nodes)
        decoded = decode_action(action, decode_spec,
                                adjacency=self._adjacency)

        # Use the Jetson-Nano-calibrated LUT (same model as DiSNet/MODNN baselines)
        from run_rl_live import measure_rl_plan_latency_ms
        latency = measure_rl_plan_latency_ms(
            plan=decoded,
            link_profiles=self.link_profiles,
            device="cpu",
            node_profiles=self.node_profiles,
        )
        base_reward = compute_reward(latency, self.alpha)

        # Shaped reward: penalise disconnected hub-worker assignments
        conn_penalty = 0.0
        if self._adjacency is not None:
            conn_penalty = compute_connectivity_penalty(
                decoded["group_sizes"],
                decoded["chunks"],
                decoded["hub_node"],
                decoded["assignment"],
                self._adjacency,
            )

        reward = base_reward - self.connectivity_penalty_beta * conn_penalty

        # Count distinct *compute* nodes (excludes hub if it does no work).
        # Hub is a routing node; it may or may not participate in computation.
        # We only count nodes actually assigned to a group chunk.
        used_nodes: set = set()
        for g in range(len(decoded["group_sizes"])):
            if decoded["group_sizes"][g] == 0:
                continue
            if g >= len(decoded["assignment"]):
                continue
            n_c = decoded["chunks"][g] if g < len(decoded["chunks"]) else 1
            for c in range(min(n_c, len(decoded["assignment"][g]))):
                used_nodes.add(decoded["assignment"][g][c])
        num_distinct = len(used_nodes)

        # Require hub + at least 1 worker; scale up to MIN_DISTINCT_NODES on larger nets
        min_required = max(2, min(MIN_DISTINCT_NODES, self.num_nodes - 1))
        node_penalty = 0.0
        if num_distinct < min_required:
            node_penalty = SINGLE_NODE_PENALTY
        reward -= node_penalty

        # Penalise groups where all chunks land on the same node
        # (defeats the purpose of horizontal splitting)
        diversity_penalty = 0.0
        for g in range(len(decoded["group_sizes"])):
            if decoded["group_sizes"][g] == 0:
                continue
            n_c = decoded["chunks"][g] if g < len(decoded["chunks"]) else 1
            if n_c <= 1:
                continue
            assigned = decoded["assignment"][g] if g < len(decoded["assignment"]) else []
            active = assigned[:min(n_c, len(assigned))]
            if len(set(active)) <= 1:
                diversity_penalty += WORKER_DIVERSITY_PENALTY
        reward -= diversity_penalty

        # Group-size penalty: penalises any group that holds more layers than the
        # topology-appropriate threshold.  Fires on each group independently —
        # the agent can eliminate the penalty simply by using more groups, without
        # needing to solve node-assignment balance simultaneously.
        #
        # Threshold = NUM_LAYERS / ceil(sqrt(num_nodes)):
        #   N=3,4 → 10.5  → G=2 penalty-free  (each group ≤ 10.5 layers)
        #   N=5–9 → 7.0   → G=3 penalty-free  (G=2 groups have 10.5 > 7 → penalised)
        #   N=10  → 5.25  → G=4 penalty-free  (G=3 groups have 7.0 > 5.25 → penalised)
        # Above the penalty-free floor, latency alone decides the optimal G.
        import math
        effective_threshold = NUM_LAYERS / math.ceil(math.sqrt(self.num_nodes))
        memory_penalty = 0.0
        for g_size in decoded["group_sizes"]:
            if g_size == 0:
                continue
            excess = max(0, g_size - effective_threshold)
            memory_penalty += (excess / NUM_LAYERS) * MEMORY_OVERLOAD_PENALTY
        reward -= memory_penalty

        # Bonus scales linearly with extra nodes used beyond min_required
        extra_nodes = max(0, num_distinct - min_required)
        max_extra   = max(1, self.num_nodes - min_required)
        node_util_bonus = NODE_UTIL_BONUS * (extra_nodes / max_extra)
        reward += node_util_bonus

        # vsplit_bonus removed — topology-aware memory penalty now guides G directly.
        # The dynamic threshold (NUM_LAYERS / ceil(sqrt(num_nodes))) penalises G
        # below the topology-appropriate level, letting latency decide within the
        # penalty-free range.
        num_active_groups = sum(1 for gs in decoded["group_sizes"] if gs > 0)
        vsplit_bonus = 0.0

        info = {
            "latency_ms": latency,
            "base_reward": base_reward,
            "conn_penalty": conn_penalty,
            "node_penalty": node_penalty,
            "diversity_penalty": diversity_penalty,
            "memory_penalty": memory_penalty,
            "node_util_bonus": node_util_bonus,
            "vsplit_bonus": vsplit_bonus,
            "num_active_groups": num_active_groups,
            "hub_node": decoded["hub_node"],
            "num_distinct_nodes": num_distinct,
            "num_nodes": self.num_nodes,
            "network_id": self._network_id,
            "group_sizes": decoded["group_sizes"],
            "chunks": decoded["chunks"],
            "assignment": decoded["assignment"],
            # Path/hub diagnostic info (for training log)
            "src_node": self._src_node,
            "dst_node": self._dst_node,
            "path_nodes": self._path_nodes,
            "hub_scores_norm": self._hub_scores_norm,
        }

        # One-step episode → terminated
        terminated = True
        truncated = False

        return self._current_obs, float(reward), terminated, truncated, info

    # ─────────────────────────────────────────
    # Internal helpers
    # ─────────────────────────────────────────

    def _sample_node_profiles(self):
        """Return node profiles with randomised current loads."""
        if self._inject_node_profiles is None:
            raise RuntimeError(
                "No node profiles injected. Pass inject_node_profiles from "
                "generate_profiles_from_disnet_graph()."
            )
        import copy
        nodes = copy.deepcopy(self._inject_node_profiles)
        # Randomise load for diversity
        for n in nodes:
            n["current_load"] = float(self._np_random.uniform(0.0, 0.5))
        return nodes

    def _synthetic_layer_profiles(self):
        """
        Fallback layer profiles used when ``use_offline_profiles=False``.

        Only ``layer_type``, ``activation_size``, and ``flops`` matter here:
        they feed ``encode_model_features()`` in the state encoder.
        ``forward_time_ms`` is ignored by the LUT-based latency model in
        ``run_rl_live.py`` (which reads ``LAYER_IOT_FWD_MS`` from config),
        so the random placeholder times have no effect on reward.
        """
        from config import MODEL_CFG
        profiles = []
        for idx, cfg in enumerate(MODEL_CFG):
            profiles.append({
                "layer_index": idx,
                "layer_type": cfg[0],
                "forward_time_ms": float(self._np_random.uniform(0.1, 5.0)),
                "peak_memory_bytes": 0,
                "flops": int(cfg[-1]),
                "activation_size": int(cfg[4]),
            })
        return profiles

    def _build_nx_graph(self):
        """Build a NetworkX graph from current node/link profiles."""
        try:
            import networkx as nx
            G = nx.Graph()
            n = self.num_nodes
            for i, np_ in enumerate(self.node_profiles):
                G.add_node(i, weight=np_.get("compute_capacity", 1.0))
            bw = np.array(self.link_profiles["bandwidth"])
            for i in range(min(n, bw.shape[0])):
                for j in range(i + 1, min(n, bw.shape[1])):
                    if bw[i][j] > BW_CONNECTED_THRESHOLD:
                        G.add_edge(i, j, weight=float(bw[i][j]))
            return G
        except Exception:
            return None


# ──────────────────────────────────────────────────
# Quick sanity check
# ──────────────────────────────────────────────────
if __name__ == "__main__":
    env = SplitEnv(use_offline_profiles=False)
    obs, info = env.reset()
    print(f"Observation shape: {obs.shape}")
    action = env.action_space.sample()
    obs2, reward, term, trunc, info = env.step(action)
    print(f"Reward: {reward:.4f}  Latency: {info['latency_ms']:.2f} ms")
    print(f"Groups: {info['group_sizes']}  Chunks: {info['chunks']}")
    print(f"Assignment: {info['assignment']}")
