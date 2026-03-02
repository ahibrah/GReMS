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

from typing import Any, Dict, Optional, Tuple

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
)
from action_space import ActionSpec, decode_action, compute_connectivity_penalty, DEFAULT_SPEC
from reward import compute_reward_from_plan
from state_encoder import encode_state, state_dim
from profiling import (
    load_layer_profiles,
    load_link_profiles,
    load_node_profiles,
    profile_nodes,
    profile_links,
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

    metadata = {"render_modes": ["human"]}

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
        Parameters
        ----------
        num_nodes : int
            Number of IoT nodes.
        max_groups : int
            Maximum vertical groups.
        max_chunks : int
            Maximum horizontal chunks per group.
        alpha : float
            Reward scaling factor.
        use_offline_profiles : bool
            If True, load pre-saved profiling data (you must have run
            ``profiling.collect_and_save_all()`` first).  Otherwise
            generate synthetic profiles at each reset.
        seed : int, optional
            Random seed.
        network_id : int, optional
            Index of the DiSNet network (0-3).  Encoded in the
            observation so the agent can learn per-topology strategies.
        """
        super().__init__()

        self.num_nodes = num_nodes
        self.max_groups = max_groups
        self.max_chunks = max_chunks
        self.alpha = alpha
        self.use_offline = use_offline_profiles

        # Injected profiles (e.g. from DiSNet graph) override synthetic/offline
        self._inject_node_profiles = inject_node_profiles
        self._inject_link_profiles = inject_link_profiles
        self._network_id = network_id

        self.spec_action = ActionSpec(
            num_layers=NUM_LAYERS,
            max_groups=max_groups,
            max_chunks=max_chunks,
            num_nodes=num_nodes,
        )

        # ── Spaces ──
        obs_dim = state_dim(num_nodes, max_groups)
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(obs_dim,), dtype=np.float32
        )
        # Discrete action (MultiDiscrete)
        self.action_space = spaces.MultiDiscrete(
            self.spec_action.multi_discrete_nvec
        )

        # ── Profiling data (loaded once or regenerated) ──
        self.layer_profiles = None
        self.node_profiles = None
        self.link_profiles = None

        if self.use_offline:
            try:
                self.layer_profiles = load_layer_profiles()
                logger.info("Loaded offline layer profiles (%d layers).",
                            len(self.layer_profiles))
            except FileNotFoundError:
                logger.warning("Offline layer profiles not found – "
                               "will generate synthetic data.")
                self.use_offline = False

        # Seed
        if seed is not None:
            self._np_random = np.random.default_rng(seed)
        else:
            self._np_random = np.random.default_rng()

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
        if self._inject_link_profiles is not None:
            # Injected (e.g. DiSNet graph) — fixed topology
            self.link_profiles = self._inject_link_profiles
        elif self.link_profiles is None or not self.use_offline:
            self.link_profiles = self._sample_link_profiles()
        else:
            try:
                self.link_profiles = load_link_profiles()
            except FileNotFoundError:
                self.link_profiles = self._sample_link_profiles()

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
        decoded = decode_action(action, self.spec_action,
                                adjacency=self._adjacency)

        base_reward, latency = compute_reward_from_plan(
            group_sizes=decoded["group_sizes"],
            chunks=decoded["chunks"],
            hub_node=decoded["hub_node"],
            assignment=decoded["assignment"],
            layer_profiles=self.layer_profiles,
            node_profiles=self.node_profiles,
            link_profiles=self.link_profiles,
            alpha=self.alpha,
        )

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

        reward = base_reward - CONNECTIVITY_PENALTY_BETA * conn_penalty

        # Count distinct nodes used (for logging)
        used_nodes: set = set()
        used_nodes.add(decoded["hub_node"])
        for g in range(len(decoded["group_sizes"])):
            if decoded["group_sizes"][g] == 0:
                continue
            if g >= len(decoded["assignment"]):
                continue
            n_c = decoded["chunks"][g] if g < len(decoded["chunks"]) else 1
            for c in range(min(n_c, len(decoded["assignment"][g]))):
                used_nodes.add(decoded["assignment"][g][c])
        num_distinct = len(used_nodes)

        # Penalise single-node plans — force distribution
        node_penalty = 0.0
        if num_distinct < MIN_DISTINCT_NODES:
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

        info = {
            "latency_ms": latency,
            "base_reward": base_reward,
            "conn_penalty": conn_penalty,
            "node_penalty": node_penalty,
            "diversity_penalty": diversity_penalty,
            "hub_node": decoded["hub_node"],
            "num_distinct_nodes": num_distinct,
            "group_sizes": decoded["group_sizes"],
            "chunks": decoded["chunks"],
            "assignment": decoded["assignment"],
        }

        # One-step episode → terminated
        terminated = True
        truncated = False

        return self._current_obs, float(reward), terminated, truncated, info

    # ─────────────────────────────────────────
    # Internal helpers
    # ─────────────────────────────────────────

    def _sample_node_profiles(self):
        """Generate node profiles with randomised current loads."""
        if self._inject_node_profiles is not None:
            # Use injected profiles (e.g. from DiSNet graph), copy to avoid mutation
            import copy
            nodes = copy.deepcopy(self._inject_node_profiles)
        elif self.use_offline:
            try:
                nodes = load_node_profiles()
            except FileNotFoundError:
                nodes = profile_nodes(num_nodes=self.num_nodes)
        else:
            nodes = profile_nodes(num_nodes=self.num_nodes)

        # Randomise load for diversity
        for n in nodes:
            n["current_load"] = float(self._np_random.uniform(0.0, 0.5))
        return nodes

    def _sample_link_profiles(self):
        """Generate synthetic link profiles."""
        if self._inject_link_profiles is not None:
            return self._inject_link_profiles
        return profile_links(num_nodes=self.num_nodes, measure_real=False)

    def _synthetic_layer_profiles(self):
        """Fallback: build layer profiles from MODEL_CFG constants."""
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
