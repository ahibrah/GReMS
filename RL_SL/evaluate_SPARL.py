"""evaluate_SPARL.py – Dynamic multi-sequence evaluator for the SPARL agent.

For each test network:
  - Runs ``num_sequences`` independent trajectories, each of ``num_steps`` steps.
  - At every step, both the MMPP compute-load and G-E link-BW Markov chains
    advance by one transition via ``env.advance_dynamics()``.  Channel conditions
    therefore change at every step, starting from the all-GOOD initial state and
    evolving toward the 20 % BAD steady-state over the trajectory.
  - At **each step**, DiSNet and MoDNN are evaluated on the *same* current channel
    state as SPARL, so the comparison is exactly fair.
  - Latency is recorded per-step, per-sequence, and aggregated per network size.
  - Results are saved to JSON and optional plots are generated.

Designed for SPARL checkpoints from ``train_SPARL.py``.

Typical usage
-------------
    python evaluate_SPARL.py \\
        --model checkpoints/variable_networks_SPARL_K9/sparl_best.pt \\
        --run-id K9 \\
        --topology-tag rgg \\
        --num-sequences 10 \\
        --num-steps 50 \\
        --save-json results/SPARL_K9_rgg_dynamic.json \\
        --plot-dir  plots/eval_SPARL_K9_rgg
"""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor, TimeoutError as _TimeoutError
from pathlib import Path
from typing import Dict, List, Optional

import networkx as nx
import numpy as np
import torch

from config import (
    BW_CONNECTED_THRESHOLD,
    CHECKPOINT_DIR,
    COMPUTE_SLOWDOWN_MAX,
    DEVICE,
    DEVICE_SCALING_DIMINISHING_RETURN,
    DISNET_BW_CAP,
    EPISODE_LENGTH,
    MAX_NODES,
    SEED,
    VARIABLE_NETWORKS_DIR,
    VARIABLE_TEST_SIZES,
    VARIABLE_TRAIN_SIZES,
)
from environment import SplitEnv
from gnn_model import build_model
from generate_variable_networks import get_variable_network_paths
from profiling import generate_profiles_from_disnet_graph
from utils import set_seed, setup_logging

logger = setup_logging("evaluate_SPARL")

PLOT_DIR = Path(__file__).resolve().parent / "plots"

# Max seconds to wait for one DiSNet or MoDNN call.
# Small graphs (n <= 10) are fast; 30 s is generous.
_BASELINE_TIMEOUT_S = 30

# Sizes that are too expensive for DiSNet / MoDNN (select_path is exponential)
_LARGE_NODE_THRESHOLD = 11


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def _run_with_timeout(fn, *args, timeout: int = _BASELINE_TIMEOUT_S, **kwargs):
    with ThreadPoolExecutor(max_workers=1) as ex:
        fut = ex.submit(fn, *args, **kwargs)
        return fut.result(timeout=timeout)


def _build_step_graph(env: SplitEnv) -> nx.Graph:
    """Build a NetworkX graph from the env's *current* MMPP + G-E state.

    All baselines (DiSNet, MoDNN, EnSplit) receive:
      - ``G.nodes[i]["weight"]``  = effective compute weight (float)
      - ``G[u][v]["weight"]``     = current G-E-degraded BW in **Mbit/s** (int)

    Node weight applies the same M/M/1 load model used by run_rl_live.py:
        eff_w = speedup(capacity) / slowdown(load)
    so all baselines experience the same MMPP compute conditions as SPARL.

    ``env.link_profiles["bandwidth"]`` is in MB/s; multiply by 8 → Mbit/s.
    Only edges where ``env._adjacency[u,v] == 1`` are included.
    """
    G = nx.Graph()
    for i, prof in enumerate(env.node_profiles):
        capacity = float(prof["compute_capacity"])
        load     = float(prof.get("current_load", 0.0))
        speedup  = 1.0 + DEVICE_SCALING_DIMINISHING_RETURN * max(capacity - 1.0, 0.0)
        rho      = max(0.0, min(load, 1.0 - 1e-6))
        slowdown = min(1.0 / (1.0 - rho), COMPUTE_SLOWDOWN_MAX)
        eff_w    = max(speedup / slowdown, 1e-3)
        G.add_node(i, weight=eff_w)

    bw_mb = np.array(env.link_profiles["bandwidth"])
    adj   = env._adjacency
    n     = env.num_nodes

    for u in range(n):
        for v in range(u + 1, n):
            if adj[u, v] == 1.0:
                bw_mbit = float(bw_mb[u, v]) * 8.0  # MB/s → Mbit/s
                G.add_edge(u, v, weight=max(1, int(round(bw_mbit))))

    return G


def _float(x) -> Optional[float]:
    """Return Python float or None (safe for JSON serialisation)."""
    return float(x) if x is not None else None


# ─────────────────────────────────────────────────────────────────────────────
# Per-network evaluation
# ─────────────────────────────────────────────────────────────────────────────

def evaluate_one_network(
    ac: torch.nn.Module,
    env: SplitEnv,
    num_sequences: int = 10,
    num_steps: int = 50,
    warmup_steps: int = 0,
    frozen_warmup: int = 0,
    run_baselines: bool = True,
    device: str = DEVICE,
    baseline_timeout_s: int = _BASELINE_TIMEOUT_S,
    max_consecutive_baseline_failures: int = 999,
    ensplit_checkpoint: Optional[str] = None,
    run_disnet: bool = True,
    run_modnn:  bool = True,
) -> Dict:
    """Evaluate SPARL (+ DiSNet/MoDNN) on one network over dynamic trajectories.

    Each sequence is an independent trajectory of ``num_steps`` steps.
    ``frozen_warmup`` advances are applied before the frozen baseline takes its
    step-0 snapshot (default 0 = pristine all-GOOD state).  ``warmup_steps``
    additional advances are then applied before the adaptive SPARL recording
    begins.  Setting frozen_warmup=0, warmup_steps=10 means the frozen policy
    commits to a plan in ideal conditions while the adaptive agent starts from
    a realistically degraded state — isolating the value of online adaptation.

    ``baseline_timeout_s``: per-step wall-clock timeout for DiSNet/MoDNN calls.
    ``max_consecutive_baseline_failures``: give up on a baseline for the rest of
    the current sequence after this many consecutive None results (timeout or
    error).  Resets at the start of each new sequence.
    """
    _run_disnet = _run_modnn = _run_ensplit = None
    if run_baselines:
        if run_disnet:
            try:
                from run_disnet_live import run_disnet_on_graph as _rd
                _run_disnet = _rd
            except Exception as e:
                logger.warning("DiSNet import failed — skipping DiSNet baseline: %s", e)
        if run_modnn:
            try:
                from run_modnn_live import run_modnn_on_graph as _rm
                _run_modnn = _rm
            except Exception as e:
                logger.warning("MoDNN import failed — skipping MoDNN baseline: %s", e)
        try:
            from run_ensplit_live import run_ensplit_on_graph as _re
            _run_ensplit = _re
        except Exception as e:
            logger.warning("EnSplit import failed — skipping EnSplit baseline: %s", e)

    from dataclasses import replace as _dc_replace
    from action_space import decode_action as _decode_action
    from run_rl_live import measure_rl_plan_latency_ms as _measure_lat

    ac.eval()
    sequences: List[Dict] = []
    edges: Optional[List] = None

    for seq_idx in range(num_sequences):
        # Fresh start: reset to all-GOOD G-E state
        obs, _ = env.reset()

        # Snapshot frozen action at pristine state (after frozen_warmup advances)
        for _ in range(frozen_warmup):
            obs = env.advance_dynamics()
        obs_t_frozen = torch.as_tensor(obs, dtype=torch.float32, device=device)
        with torch.no_grad():
            frozen_action_init, _, _ = ac.act(obs_t_frozen, deterministic=True)
        frozen_action: Optional[np.ndarray] = frozen_action_init.cpu().numpy()

        # Additional burn-in for adaptive SPARL starting state
        for _ in range(warmup_steps):
            obs = env.advance_dynamics()

        if edges is None:
            _n   = env.num_nodes
            _adj = env._adjacency
            edges = [[int(u), int(v)]
                     for u in range(_n) for v in range(u + 1, _n)
                     if _adj[u, v] == 1.0]

        _decode_spec  = _dc_replace(env.spec_action, num_nodes=env.num_nodes)

        # Per-sequence give-up state for baselines (reset each new sequence)
        disnet_fail_streak:  int = 0
        modnn_fail_streak:   int = 0
        ensplit_fail_streak: int = 0
        disnet_gave_up:      bool = False
        modnn_gave_up:       bool = False
        ensplit_gave_up:     bool = False

        step_records: List[Dict] = []

        for step_num in range(num_steps):
            obs_t = torch.as_tensor(obs, dtype=torch.float32, device=device)

            # ── Snapshot current channel state ──
            node_profs = env.node_profiles
            mean_load  = float(np.mean([p["current_load"] for p in node_profs]))
            frac_high  = float(np.mean([
                1.0 if p["current_load"] > 0.5 else 0.0 for p in node_profs
            ]))
            bw_mb = np.array(env.link_profiles["bandwidth"])
            adj   = env._adjacency
            mask  = (adj == 1.0) & ~np.eye(env.num_nodes, dtype=bool)
            mean_eff_bw_mbit = float(np.mean(bw_mb[mask]) * 8.0) if mask.any() else 0.0

            # ── Baselines: DiSNet, MoDNN, EnSplit on same current channel state ──
            disnet_lat_ms:  Optional[float] = None
            modnn_lat_ms:   Optional[float] = None
            ensplit_lat_ms: Optional[float] = None

            _try_baselines = (
                run_baselines
                and (_run_disnet is not None or _run_modnn is not None
                     or _run_ensplit is not None)
                and not (disnet_gave_up and modnn_gave_up and ensplit_gave_up)
            )
            if _try_baselines:
                G_step = _build_step_graph(env)
                src    = env._src_node
                dst    = env._dst_node

                if _run_disnet is not None and not disnet_gave_up:
                    try:
                        res = _run_with_timeout(
                            _run_disnet, G_step,
                            max_bandwidth=DISNET_BW_CAP,
                            num_runs=1,
                            input_node=src,
                            output_node=dst,
                            device="cpu",
                            timeout=baseline_timeout_s,
                        )
                        disnet_lat_ms = _float(res.get("latency_ms"))
                        disnet_fail_streak = 0
                    except (_TimeoutError, Exception) as e:
                        logger.debug("DiSNet step %d seq %d failed: %s", step_num, seq_idx, e)
                        disnet_fail_streak += 1
                        if disnet_fail_streak >= max_consecutive_baseline_failures:
                            disnet_gave_up = True
                            logger.debug("DiSNet gave up after %d consecutive failures (seq %d)",
                                         disnet_fail_streak, seq_idx)

                if _run_modnn is not None and not modnn_gave_up:
                    try:
                        res = _run_with_timeout(
                            _run_modnn, G_step,
                            max_bandwidth=DISNET_BW_CAP,
                            num_runs=1,
                            input_node=src,
                            device="cpu",
                            timeout=baseline_timeout_s,
                        )
                        modnn_lat_ms = _float(res.get("latency_ms"))
                        modnn_fail_streak = 0
                    except (_TimeoutError, Exception) as e:
                        logger.debug("MoDNN step %d seq %d failed: %s", step_num, seq_idx, e)
                        modnn_fail_streak += 1
                        if modnn_fail_streak >= max_consecutive_baseline_failures:
                            modnn_gave_up = True
                            logger.debug("MoDNN gave up after %d consecutive failures (seq %d)",
                                         modnn_fail_streak, seq_idx)

                if _run_ensplit is not None and not ensplit_gave_up:
                    try:
                        res = _run_with_timeout(
                            _run_ensplit, G_step,
                            max_bandwidth=DISNET_BW_CAP,
                            num_runs=1,
                            input_node=src,
                            output_node=dst,
                            device="cpu",
                            checkpoint_path=ensplit_checkpoint,
                            timeout=baseline_timeout_s,
                        )
                        ensplit_lat_ms = _float(res.get("latency_ms"))
                        ensplit_fail_streak = 0
                    except (_TimeoutError, Exception) as e:
                        logger.debug("EnSplit step %d seq %d failed: %s", step_num, seq_idx, e)
                        ensplit_fail_streak += 1
                        if ensplit_fail_streak >= max_consecutive_baseline_failures:
                            ensplit_gave_up = True
                            logger.debug("EnSplit gave up after %d consecutive failures (seq %d)",
                                         ensplit_fail_streak, seq_idx)

            # ── SPARL acts on current obs ──
            with torch.no_grad():
                action, _, _ = ac.act(obs_t, deterministic=True)
            action_np = action.cpu().numpy()

            # ── Decode split plan for recording ──
            decoded      = _decode_action(action_np, _decode_spec,
                                          adjacency=env._base_adjacency)
            hub_node     = int(decoded["hub_node"])
            # Collect all non-hub workers across active groups (hub is always index 0)
            worker_nodes = sorted({
                int(node)
                for g in range(decoded["num_active_groups"])
                if g < len(decoded["assignment"])
                for node in decoded["assignment"][g][1:]
            })

            # ── Frozen SPARL: pristine step-0 plan evaluated on current channel state ──
            frozen_lat_ms: Optional[float] = None
            if frozen_action is not None:
                try:
                    frozen_decoded = _decode_action(frozen_action, _decode_spec,
                                                    adjacency=env._base_adjacency)
                    frozen_lat_ms = _float(_measure_lat(
                        plan=frozen_decoded,
                        link_profiles=env.link_profiles,
                        node_profiles=env.node_profiles,
                        device="cpu",
                    ))
                except Exception:
                    pass

            _, _, _, _, info = env.step(action_np)

            connected = info.get("conn_penalty", 0.0) == 0.0

            step_records.append({
                "step":             step_num,
                "rl_lat_ms":        _float(info["latency_ms"]),
                "frozen_lat_ms":    frozen_lat_ms,
                "disnet_lat_ms":    disnet_lat_ms,
                "modnn_lat_ms":     modnn_lat_ms,
                "ensplit_lat_ms":   ensplit_lat_ms,
                "mean_load":        mean_load,
                "frac_high":        frac_high,
                "mean_eff_bw_mbit": mean_eff_bw_mbit,
                "node_loads":       [float(p["current_load"]) for p in node_profs],
                "link_bws_mbit":    [float(bw_mb[u, v]) * 8.0 for u, v in (edges or [])],
                "connected":        connected,
                "hub_node":         hub_node,
                "worker_nodes":     worker_nodes,
            })

            # ── Advance both Markov chains for the next step ──
            obs = env.advance_dynamics()

        # ── Aggregate over steps in this sequence ──
        rl_lats      = [s["rl_lat_ms"]      for s in step_records]
        d_lats       = [s["disnet_lat_ms"]  for s in step_records if s["disnet_lat_ms"]  is not None]
        m_lats       = [s["modnn_lat_ms"]   for s in step_records if s["modnn_lat_ms"]   is not None]
        e_lats       = [s["ensplit_lat_ms"] for s in step_records if s["ensplit_lat_ms"] is not None]
        conn_steps   = [s for s in step_records if s["connected"]]
        rl_conn_lats = [s["rl_lat_ms"] for s in conn_steps]
        conn_rate    = float(len(conn_steps)) / len(step_records) if step_records else 0.0

        sequences.append({
            "seq_idx":                seq_idx,
            "steps":                  step_records,
            "rl_mean_lat_ms":         _float(np.mean(rl_lats)),
            "rl_mean_lat_ms_conn":    _float(np.mean(rl_conn_lats)) if rl_conn_lats else None,
            "disnet_mean_lat_ms":     _float(np.mean(d_lats)) if d_lats else None,
            "modnn_mean_lat_ms":      _float(np.mean(m_lats)) if m_lats else None,
            "ensplit_mean_lat_ms":    _float(np.mean(e_lats)) if e_lats else None,
            "connectivity_rate":      conn_rate,
            "n_connected_steps":      len(conn_steps),
            "n_total_steps":          len(step_records),
        })

    # ── Aggregate over all sequences ──
    all_steps   = [s for seq in sequences for s in seq["steps"]]
    all_rl      = [s["rl_lat_ms"]      for s in all_steps]
    all_d       = [s["disnet_lat_ms"]  for s in all_steps if s["disnet_lat_ms"]  is not None]
    all_m       = [s["modnn_lat_ms"]   for s in all_steps if s["modnn_lat_ms"]   is not None]
    all_e       = [s["ensplit_lat_ms"] for s in all_steps if s["ensplit_lat_ms"] is not None]
    conn_steps  = [s for s in all_steps if s["connected"]]
    all_rl_conn = [s["rl_lat_ms"] for s in conn_steps]

    n_total = len(all_steps)
    n_conn  = len(conn_steps)
    d_total = len(all_d)
    m_total = len(all_m)
    e_total = len(all_e)

    rl_beat_d = sum(
        1 for s in all_steps
        if s["disnet_lat_ms"] is not None and s["rl_lat_ms"] < s["disnet_lat_ms"]
    )
    rl_beat_m = sum(
        1 for s in all_steps
        if s["modnn_lat_ms"] is not None and s["rl_lat_ms"] < s["modnn_lat_ms"]
    )
    rl_beat_e = sum(
        1 for s in all_steps
        if s["ensplit_lat_ms"] is not None and s["rl_lat_ms"] < s["ensplit_lat_ms"]
    )
    # Win rate conditioned on connected plans only (fair comparison)
    rl_beat_d_conn = sum(
        1 for s in conn_steps
        if s["disnet_lat_ms"] is not None and s["rl_lat_ms"] < s["disnet_lat_ms"]
    )
    rl_beat_m_conn = sum(
        1 for s in conn_steps
        if s["modnn_lat_ms"] is not None and s["rl_lat_ms"] < s["modnn_lat_ms"]
    )
    rl_beat_e_conn = sum(
        1 for s in conn_steps
        if s["ensplit_lat_ms"] is not None and s["rl_lat_ms"] < s["ensplit_lat_ms"]
    )
    d_conn_total = sum(1 for s in conn_steps if s["disnet_lat_ms"]  is not None)
    m_conn_total = sum(1 for s in conn_steps if s["modnn_lat_ms"]   is not None)
    e_conn_total = sum(1 for s in conn_steps if s["ensplit_lat_ms"] is not None)

    return {
        "sequences":                sequences,
        "edges":                    edges or [],
        # All-steps stats (includes disconnected penalty steps)
        "rl_mean_lat_ms":           _float(np.mean(all_rl)),
        "rl_std_lat_ms":            _float(np.std(all_rl)),
        # Connected-only stats (for paper)
        "rl_mean_lat_ms_conn":      _float(np.mean(all_rl_conn)) if all_rl_conn else None,
        "rl_std_lat_ms_conn":       _float(np.std(all_rl_conn))  if all_rl_conn else None,
        "connectivity_rate":        _float(n_conn / n_total) if n_total > 0 else None,
        "n_connected_steps":        n_conn,
        "n_total_steps":            n_total,
        # Baselines
        "disnet_mean_lat_ms":       _float(np.mean(all_d)) if all_d else None,
        "modnn_mean_lat_ms":        _float(np.mean(all_m)) if all_m else None,
        "ensplit_mean_lat_ms":      _float(np.mean(all_e)) if all_e else None,
        # Win rate (all steps)
        "rl_beat_disnet_pct":       _float(100.0 * rl_beat_d / d_total) if d_total > 0 else None,
        "rl_beat_modnn_pct":        _float(100.0 * rl_beat_m / m_total) if m_total > 0 else None,
        "rl_beat_ensplit_pct":      _float(100.0 * rl_beat_e / e_total) if e_total > 0 else None,
        # Win rate (connected steps only)
        "rl_beat_disnet_pct_conn":  _float(100.0 * rl_beat_d_conn / d_conn_total) if d_conn_total > 0 else None,
        "rl_beat_modnn_pct_conn":   _float(100.0 * rl_beat_m_conn / m_conn_total) if m_conn_total > 0 else None,
        "rl_beat_ensplit_pct_conn": _float(100.0 * rl_beat_e_conn / e_conn_total) if e_conn_total > 0 else None,
    }


# ─────────────────────────────────────────────────────────────────────────────
# Aggregation helpers
# ─────────────────────────────────────────────────────────────────────────────

def _aggregate_by_size(network_results: Dict) -> Dict:
    """Group per-network results by node count; compute size-level means."""
    buckets: Dict[int, Dict[str, list]] = {}

    for net_name, rec in network_results.items():
        n = rec["num_nodes"]
        if n not in buckets:
            buckets[n] = {"rl": [], "rl_conn": [], "disnet": [], "modnn": [], "ensplit": [],
                          "rl_beat_d": [], "rl_beat_m": [], "rl_beat_e": [],
                          "rl_beat_d_conn": [], "rl_beat_m_conn": [], "rl_beat_e_conn": [],
                          "conn_rate": []}
        b = buckets[n]
        b["rl"].append(rec["rl_mean_lat_ms"])
        if rec["rl_mean_lat_ms_conn"] is not None:
            b["rl_conn"].append(rec["rl_mean_lat_ms_conn"])
        if rec["disnet_mean_lat_ms"] is not None:
            b["disnet"].append(rec["disnet_mean_lat_ms"])
        if rec["modnn_mean_lat_ms"] is not None:
            b["modnn"].append(rec["modnn_mean_lat_ms"])
        if rec["ensplit_mean_lat_ms"] is not None:
            b["ensplit"].append(rec["ensplit_mean_lat_ms"])
        if rec["rl_beat_disnet_pct"] is not None:
            b["rl_beat_d"].append(rec["rl_beat_disnet_pct"])
        if rec["rl_beat_modnn_pct"] is not None:
            b["rl_beat_m"].append(rec["rl_beat_modnn_pct"])
        if rec["rl_beat_ensplit_pct"] is not None:
            b["rl_beat_e"].append(rec["rl_beat_ensplit_pct"])
        if rec["rl_beat_disnet_pct_conn"] is not None:
            b["rl_beat_d_conn"].append(rec["rl_beat_disnet_pct_conn"])
        if rec["rl_beat_modnn_pct_conn"] is not None:
            b["rl_beat_m_conn"].append(rec["rl_beat_modnn_pct_conn"])
        if rec["rl_beat_ensplit_pct_conn"] is not None:
            b["rl_beat_e_conn"].append(rec["rl_beat_ensplit_pct_conn"])
        if rec["connectivity_rate"] is not None:
            b["conn_rate"].append(rec["connectivity_rate"])

    summary: Dict[int, Dict] = {}
    for n, b in sorted(buckets.items()):
        summary[n] = {
            "rl_mean":                 _float(np.mean(b["rl"])),
            "rl_std":                  _float(np.std(b["rl"])),
            "rl_mean_conn":            _float(np.mean(b["rl_conn"])) if b["rl_conn"] else None,
            "rl_std_conn":             _float(np.std(b["rl_conn"]))  if b["rl_conn"] else None,
            "connectivity_rate":       _float(np.mean(b["conn_rate"])) if b["conn_rate"] else None,
            "disnet_mean":             _float(np.mean(b["disnet"])) if b["disnet"] else None,
            "disnet_std":              _float(np.std(b["disnet"]))  if b["disnet"] else None,
            "modnn_mean":              _float(np.mean(b["modnn"]))  if b["modnn"]  else None,
            "modnn_std":               _float(np.std(b["modnn"]))   if b["modnn"]  else None,
            "ensplit_mean":            _float(np.mean(b["ensplit"])) if b["ensplit"] else None,
            "ensplit_std":             _float(np.std(b["ensplit"]))  if b["ensplit"] else None,
            "rl_beat_disnet":          _float(np.mean(b["rl_beat_d"])) if b["rl_beat_d"] else None,
            "rl_beat_modnn":           _float(np.mean(b["rl_beat_m"])) if b["rl_beat_m"] else None,
            "rl_beat_ensplit":         _float(np.mean(b["rl_beat_e"])) if b["rl_beat_e"] else None,
            "rl_beat_disnet_conn":     _float(np.mean(b["rl_beat_d_conn"])) if b["rl_beat_d_conn"] else None,
            "rl_beat_modnn_conn":      _float(np.mean(b["rl_beat_m_conn"])) if b["rl_beat_m_conn"] else None,
            "rl_beat_ensplit_conn":    _float(np.mean(b["rl_beat_e_conn"])) if b["rl_beat_e_conn"] else None,
            "n_networks":              len(b["rl"]),
        }
    return summary


def _step_curves(network_results: Dict) -> Dict:
    """Average RL/DiSNet/MoDNN latency at each trajectory step across all networks & sequences.
    Returns mean, std, and repetition count per step for CI shading."""
    max_steps = max(
        (s["step"] for rec in network_results.values()
         for seq in rec["sequences"] for s in seq["steps"]),
        default=0,
    ) + 1

    step_rl:      List[List[float]] = [[] for _ in range(max_steps)]
    step_disnet:  List[List[float]] = [[] for _ in range(max_steps)]
    step_modnn:   List[List[float]] = [[] for _ in range(max_steps)]
    step_ensplit: List[List[float]] = [[] for _ in range(max_steps)]

    for rec in network_results.values():
        for seq in rec["sequences"]:
            for s in seq["steps"]:
                t = s["step"]
                step_rl[t].append(s["rl_lat_ms"])
                if s["disnet_lat_ms"] is not None:
                    step_disnet[t].append(s["disnet_lat_ms"])
                if s["modnn_lat_ms"] is not None:
                    step_modnn[t].append(s["modnn_lat_ms"])
                if s.get("ensplit_lat_ms") is not None:
                    step_ensplit[t].append(s["ensplit_lat_ms"])

    return {
        "rl":           [_float(np.mean(v)) if v else None for v in step_rl],
        "rl_std":       [_float(np.std(v))  if v else None for v in step_rl],
        "disnet":       [_float(np.mean(v)) if v else None for v in step_disnet],
        "disnet_std":   [_float(np.std(v))  if v else None for v in step_disnet],
        "modnn":        [_float(np.mean(v)) if v else None for v in step_modnn],
        "modnn_std":    [_float(np.std(v))  if v else None for v in step_modnn],
        "ensplit":      [_float(np.mean(v)) if v else None for v in step_ensplit],
        "ensplit_std":  [_float(np.std(v))  if v else None for v in step_ensplit],
        "n_reps":       max((len(v) for v in step_rl if v), default=0),
    }


# ─────────────────────────────────────────────────────────────────────────────
# Plotting
# ─────────────────────────────────────────────────────────────────────────────

def plot_sparl_results(
    size_summary: Dict,
    step_curves: Dict,
    network_results: Dict,
    plot_dir: Path,
    run_id: str,
    topology_tag: str,
) -> None:
    """Generate three plots in ``plot_dir``."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        logger.warning("matplotlib not available — skipping plots.")
        return

    plot_dir.mkdir(parents=True, exist_ok=True)
    title_prefix = f"SPARL-{run_id} [{topology_tag.upper()}]"

    # ── 1. Grouped-bar: mean latency per node size ──────────────────────────
    sizes = sorted(size_summary.keys())
    has_disnet  = any(size_summary[n]["disnet_mean"]  is not None for n in sizes)
    has_modnn   = any(size_summary[n]["modnn_mean"]   is not None for n in sizes)
    has_ensplit = any(size_summary[n].get("ensplit_mean") is not None for n in sizes)

    rl_means      = [size_summary[n]["rl_mean"]  for n in sizes]
    rl_stds       = [size_summary[n]["rl_std"]   for n in sizes]
    disnet_means  = [size_summary[n]["disnet_mean"]  or 0.0 for n in sizes]
    disnet_stds   = [size_summary[n]["disnet_std"]   or 0.0 for n in sizes]
    modnn_means   = [size_summary[n]["modnn_mean"]   or 0.0 for n in sizes]
    modnn_stds    = [size_summary[n]["modnn_std"]    or 0.0 for n in sizes]
    ensplit_means = [size_summary[n].get("ensplit_mean") or 0.0 for n in sizes]
    ensplit_stds  = [size_summary[n].get("ensplit_std")  or 0.0 for n in sizes]

    x      = np.arange(len(sizes))
    n_bars = 1 + int(has_disnet) + int(has_modnn) + int(has_ensplit)
    width  = 0.2 if n_bars == 4 else (0.25 if n_bars == 3 else (0.3 if n_bars == 2 else 0.5))
    offsets = np.linspace(-(n_bars - 1) * width / 2, (n_bars - 1) * width / 2, n_bars)

    fig, ax = plt.subplots(figsize=(max(8, len(sizes) * 1.2), 5))
    bar_idx = 0
    ax.bar(x + offsets[bar_idx], rl_means, width,
           yerr=rl_stds, capsize=3,
           label="SPARL", color="#1f77b4", zorder=3)
    bar_idx += 1
    if has_disnet:
        ax.bar(x + offsets[bar_idx], disnet_means, width,
               yerr=disnet_stds, capsize=3,
               label="DiSNet", color="#d62728", zorder=3)
        bar_idx += 1
    if has_modnn:
        ax.bar(x + offsets[bar_idx], modnn_means, width,
               yerr=modnn_stds, capsize=3,
               label="MoDNN", color="#ff7f0e", zorder=3)
        bar_idx += 1
    if has_ensplit:
        ax.bar(x + offsets[bar_idx], ensplit_means, width,
               yerr=ensplit_stds, capsize=3,
               label="EnSplit", color="#2ca02c", zorder=3)

    ax.set_xlabel("Nodes")
    ax.set_ylabel("Mean latency (ms)")
    ax.set_title(f"{title_prefix} – Mean latency vs network size")
    ax.set_xticks(x)
    ax.set_xticklabels([str(n) for n in sizes])
    ax.legend()
    ax.grid(axis="y", alpha=0.4)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(plot_dir / f"latency_vs_size.{ext}", bbox_inches="tight")
    plt.close(fig)

    # ── 2. Step-evolution: one figure per 3-size chunk for readability ────────
    # Each figure shows 3 node sizes × 3 methods = 9 lines max.
    small_results = {k: v for k, v in network_results.items()
                     if v["num_nodes"] < _LARGE_NODE_THRESHOLD}
    large_results = {k: v for k, v in network_results.items()
                     if v["num_nodes"] >= _LARGE_NODE_THRESHOLD}

    # Palette: 3 distinct colors per chunk; linestyle encodes method
    _CHUNK_COLORS = ["#1f77b4", "#2ca02c", "#9467bd"]  # blue, green, purple
    _LS = {"rl": "-", "disnet": "--", "modnn": ":", "ensplit": "-."}

    import matplotlib.cm as _cm
    for label, subset in [("small", small_results), ("large", large_results)]:
        if not subset:
            continue
        # Group networks by node size
        size_groups: Dict[int, Dict] = {}
        for k, v in subset.items():
            size_groups.setdefault(v["num_nodes"], {})[k] = v
        sorted_sizes = sorted(size_groups.keys())

        # Reference n_steps
        ref_curves = _step_curves(subset)
        n_steps   = len(ref_curves["rl"])
        steps     = list(range(n_steps))
        tick_step = max(1, n_steps // 10)

        # Split sizes into chunks of 3
        chunk_size = 3
        chunks = [sorted_sizes[i:i + chunk_size]
                  for i in range(0, len(sorted_sizes), chunk_size)]

        for chunk_idx, chunk in enumerate(chunks):
            fig, ax = plt.subplots(figsize=(max(8, n_steps // 5), 5))
            chunk_n_reps = 0
            for ci, n in enumerate(chunk):
                color = _CHUNK_COLORS[ci % len(_CHUNK_COLORS)]
                grp   = size_groups[n]
                c     = _step_curves(grp)
                chunk_n_reps = c["n_reps"]

                def _arr(key, _c=c):
                    return np.array([v if v is not None else np.nan for v in _c[key]])

                rl_mean = _arr("rl");     rl_std = _arr("rl_std")
                ax.plot(steps, rl_mean, color=color, linestyle=_LS["rl"],
                        linewidth=2.0, label=f"SPARL  n={n}")
                ax.fill_between(steps, rl_mean - rl_std, rl_mean + rl_std,
                                color=color, alpha=0.15)

                if any(v is not None for v in c["disnet"]):
                    dis_mean = _arr("disnet"); dis_std = _arr("disnet_std")
                    ax.plot(steps, dis_mean, color=color, linestyle=_LS["disnet"],
                            linewidth=1.6, label=f"DiSNet n={n}")
                    ax.fill_between(steps, dis_mean - dis_std, dis_mean + dis_std,
                                    color=color, alpha=0.10)

                if any(v is not None for v in c["modnn"]):
                    mod_mean = _arr("modnn"); mod_std = _arr("modnn_std")
                    ax.plot(steps, mod_mean, color=color, linestyle=_LS["modnn"],
                            linewidth=1.6, label=f"MoDNN  n={n}")
                    ax.fill_between(steps, mod_mean - mod_std, mod_mean + mod_std,
                                    color=color, alpha=0.10)

                if any(v is not None for v in c["ensplit"]):
                    ens_mean = _arr("ensplit"); ens_std = _arr("ensplit_std")
                    ax.plot(steps, ens_mean, color=color, linestyle=_LS["ensplit"],
                            linewidth=1.6, label=f"EnSplit n={n}")
                    ax.fill_between(steps, ens_mean - ens_std, ens_mean + ens_std,
                                    color=color, alpha=0.10)

            size_range = f"n={chunk[0]}–{chunk[-1]}" if len(chunk) > 1 else f"n={chunk[0]}"
            rep_note = f", {chunk_n_reps} repetitions" if chunk_n_reps else ""
            ax.set_xlabel("Step")
            ax.set_ylabel("Latency (ms)")
            ax.set_title(f"{title_prefix} – {label}  [{size_range}{rep_note}]")
            ax.set_xticks(steps[::tick_step])
            ax.legend(fontsize=8)
            ax.grid(alpha=0.4)
            fig.tight_layout()
            suffix = f"{label}_{chunk_idx + 1}"
            for ext in ("pdf", "png"):
                fig.savefig(plot_dir / f"step_evolution_{suffix}.{ext}",
                            bbox_inches="tight")
            plt.close(fig)

    # ── 3. Win-rate (connected steps only) + connectivity rate, per size ───
    sizes_small = [n for n in sizes if n < _LARGE_NODE_THRESHOLD]
    win_d_conn = [size_summary[n]["rl_beat_disnet_conn"] for n in sizes_small
                  if size_summary[n]["rl_beat_disnet_conn"] is not None]
    win_m_conn = [size_summary[n]["rl_beat_modnn_conn"]  for n in sizes_small
                  if size_summary[n]["rl_beat_modnn_conn"]  is not None]
    win_e_conn = [size_summary[n].get("rl_beat_ensplit_conn") for n in sizes_small
                  if size_summary[n].get("rl_beat_ensplit_conn") is not None]
    conn_rates = [size_summary[n]["connectivity_rate"] for n in sizes_small
                  if size_summary[n]["connectivity_rate"] is not None]

    if win_d_conn or win_m_conn or win_e_conn:
        x_s     = np.arange(len(sizes_small))
        n_bars  = int(bool(win_d_conn)) + int(bool(win_m_conn)) + int(bool(win_e_conn))
        offsets = np.linspace(-0.2, 0.2, max(n_bars, 2))
        bar_w   = 0.25
        fig, ax = plt.subplots(figsize=(max(6, len(sizes_small) * 1.2), 5))
        bi = 0
        if win_d_conn:
            ax.bar(x_s + offsets[bi],
                   [size_summary[n]["rl_beat_disnet_conn"] or 0 for n in sizes_small],
                   bar_w, label="vs DiSNet (conn. only)", color="#2ca02c", zorder=3)
            bi += 1
        if win_m_conn:
            ax.bar(x_s + offsets[bi],
                   [size_summary[n]["rl_beat_modnn_conn"] or 0 for n in sizes_small],
                   bar_w, label="vs MoDNN (conn. only)", color="#9467bd", zorder=3)
            bi += 1
        if win_e_conn:
            ax.bar(x_s + offsets[bi],
                   [size_summary[n].get("rl_beat_ensplit_conn") or 0 for n in sizes_small],
                   bar_w, label="vs EnSplit (conn. only)", color="#d62728", zorder=3)
        ax.axhline(50, linestyle="--", color="gray", alpha=0.6, label="50 % line")
        ax.set_ylim(0, 105)
        ax.set_xlabel("Nodes")
        ax.set_ylabel("Win rate (%)")
        ax.set_title(f"{title_prefix} – SPARL win rate vs baselines")
        ax.set_xticks(x_s)
        ax.set_xticklabels([str(n) for n in sizes_small])
        ax.legend()
        ax.grid(axis="y", alpha=0.4)
        fig.tight_layout()
        for ext in ("pdf", "png"):
            fig.savefig(plot_dir / f"win_rate.{ext}", bbox_inches="tight")
        plt.close(fig)

    # ── 4. Connectivity rate per size ────────────────────────────────────────
    if conn_rates:
        x_s = np.arange(len(sizes_small))
        fig, ax = plt.subplots(figsize=(max(6, len(sizes_small) * 1.2), 4))
        ax.bar(x_s,
               [size_summary[n]["connectivity_rate"] * 100 for n in sizes_small],
               0.5, color="#1f77b4", zorder=3)
        ax.axhline(100, linestyle="--", color="gray", alpha=0.4)
        ax.set_ylim(0, 110)
        ax.set_xlabel("Nodes")
        ax.set_ylabel("Connectivity rate (%)")
        ax.set_title(f"{title_prefix} – Connectivity rate")
        ax.set_xticks(x_s)
        ax.set_xticklabels([str(n) for n in sizes_small])
        ax.grid(axis="y", alpha=0.4)
        fig.tight_layout()
        for ext in ("pdf", "png"):
            fig.savefig(plot_dir / f"connectivity_rate.{ext}", bbox_inches="tight")
        plt.close(fig)

    logger.info("Plots saved to %s", plot_dir)


# ─────────────────────────────────────────────────────────────────────────────
# Per-network dynamics plot
# ─────────────────────────────────────────────────────────────────────────────

def plot_network_dynamics(
    net_name: str,
    net_rec: Dict,
    plot_dir: Path,
) -> None:
    """Three-panel per-network figure: node load / link BW / latency over steps.

    Three-panel figure with mean ± 1σ band across all sequences.
    Panels: node load, link BW, and per-method latency (SPARL/DiSNet/MoDNN).

    Saved to ``plot_dir/dynamics/{net_name}.png``.
    """
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return

    seqs   = net_rec.get("sequences", [])
    n_seqs = len(seqs)
    if n_seqs == 0:
        return

    n_steps = max((len(seq["steps"]) for seq in seqs), default=0)
    steps   = np.arange(n_steps)
    tick_step = max(1, n_steps // 10)
    n_links   = len(net_rec.get("edges", []))

    # Build (n_seqs × n_steps) arrays for each signal
    # frac_high: fraction of nodes in HIGH state (> 0.45 load) per step
    # std_load:  std of load *across nodes* per step — shows within-step spread
    _has_frac = "frac_high" in seqs[0]["steps"][0]
    _has_nloads = "node_loads" in seqs[0]["steps"][0]

    if _has_frac:
        frac_high = np.array([[s["frac_high"] for s in seq["steps"]] for seq in seqs], dtype=float)
    else:
        frac_high = np.array([[s["mean_load"] for s in seq["steps"]] for seq in seqs], dtype=float)

    if _has_nloads:
        # std across nodes at each step: shape (n_seqs, n_steps)
        std_load = np.array([[float(np.std(s["node_loads"])) for s in seq["steps"]] for seq in seqs], dtype=float)
    else:
        std_load = None

    bws  = np.array([[s["mean_eff_bw_mbit"]  for s in seq["steps"]] for seq in seqs], dtype=float)
    rl_l = np.array([[s["rl_lat_ms"]         for s in seq["steps"]] for seq in seqs], dtype=float)

    d_raw  = [[s["disnet_lat_ms"] for s in seq["steps"]] for seq in seqs]
    m_raw  = [[s["modnn_lat_ms"]  for s in seq["steps"]] for seq in seqs]
    d_l    = np.array(d_raw, dtype=float)
    m_l    = np.array(m_raw, dtype=float)
    _has_d = not np.all(np.isnan(d_l))
    _has_m = not np.all(np.isnan(m_l))

    def _band(ax, arr, color, label, linestyle="-"):
        with np.errstate(all="ignore"):
            mean = np.nanmean(arr, axis=0)
        valid = ~np.isnan(mean)
        if not valid.any():
            return
        ax.plot(steps[valid], mean[valid], color=color, linewidth=2,
                linestyle=linestyle, label=label)

    n_panels = 4 if std_load is not None else 3
    fig, axes = plt.subplots(n_panels, 1, figsize=(9, 2.2 * n_panels + 1), sharex=True)

    # ── Panel 1: fraction of nodes in HIGH load state ────────────────────────
    ax1 = axes[0]
    frac_label = "frac. nodes in HIGH load state" if _has_frac else "mean load ρ (fallback)"
    _band(ax1, frac_high, "#4878cf", frac_label)
    ax1.set_ylabel("Fraction HIGH\n(nodes in HIGH state)")
    ax1.set_ylim(-0.05, 1.05)
    ax1.set_title(f"{net_name}  –  {net_rec['num_nodes']} nodes, {n_links} links")
    ax1.legend(fontsize=7)
    ax1.grid(alpha=0.3)

    # ── Panel 2: std of load across nodes (within-step variability) ──────────
    if std_load is not None:
        ax2 = axes[1]
        _band(ax2, std_load, "#9467bd", "node load std. dev. across N nodes")
        ax2.set_ylabel("Load σ\n(std. dev. across nodes)")
        ax2.set_ylim(bottom=0)
        ax2.legend(fontsize=7)
        ax2.grid(alpha=0.3)
        ax_bw  = axes[2]
        ax_lat = axes[3]
    else:
        ax_bw  = axes[1]
        ax_lat = axes[2]

    # ── Panel: mean effective link BW ────────────────────────────────────────
    _band(ax_bw, bws, "#e8762b", "mean effective link bandwidth")
    ax_bw.set_ylabel("Mean link BW\n(Mbit/s)")
    ax_bw.set_ylim(bottom=0)
    ax_bw.legend(fontsize=7)
    ax_bw.grid(alpha=0.3)

    # ── Panel: latency per method ─────────────────────────────────────────────
    _band(ax_lat, rl_l, "#1f77b4", "SPARL")
    if _has_d:
        _band(ax_lat, d_l, "#d62728", "DiSNet", linestyle="--")
    if _has_m:
        _band(ax_lat, m_l, "#ff7f0e", "MoDNN",  linestyle=":")
    ax_lat.legend(fontsize=8)
    ax_lat.set_ylabel("Latency (ms)")
    ax_lat.set_xlabel("Step")
    ax_lat.set_xticks(steps[::tick_step])
    ax_lat.grid(alpha=0.3)

    fig.tight_layout()
    out_path = plot_dir / "dynamics" / f"{net_name}.png"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight", dpi=90)
    plt.close(fig)


def plot_split_adaptation(
    net_name: str,
    net_rec: Dict,
    plot_dir: Path,
) -> None:
    """Two-panel figure showing SPARL's adaptive plan changes alongside channel state.

    Panel 1 — Hub selection + link BW over steps:
        Thin lines = individual sequences (hub_node as step function).
        Right y-axis = mean link BW for reference.

    Panel 2 — Frozen vs adaptive SPARL latency (+ DiSNet/MoDNN):
        Directly shows the benefit of online adaptation: gap between
        adaptive SPARL and the frozen step-0 plan.

    Saved to ``plot_dir/adaptation/{net_name}.png``.
    """
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return

    seqs = net_rec.get("sequences", [])
    if not seqs or "hub_node" not in seqs[0]["steps"][0]:
        return   # old JSON without split-plan fields

    n_seqs  = len(seqs)
    n_steps = max(len(seq["steps"]) for seq in seqs)
    steps   = np.arange(n_steps)
    tick_step = max(1, n_steps // 10)
    n_nodes = net_rec.get("num_nodes", 10)
    n_links = len(net_rec.get("edges", []))

    # ── Build arrays ─────────────────────────────────────────────────────────
    bws        = np.array([[s["mean_eff_bw_mbit"]  for s in seq["steps"]] for seq in seqs], dtype=float)
    rl_l       = np.array([[s["rl_lat_ms"]         for s in seq["steps"]] for seq in seqs], dtype=float)
    frozen_raw = [[s.get("frozen_lat_ms") for s in seq["steps"]] for seq in seqs]
    frozen_l   = np.array(frozen_raw, dtype=float)
    d_l        = np.array([[s["disnet_lat_ms"] for s in seq["steps"]] for seq in seqs], dtype=float)
    m_l        = np.array([[s["modnn_lat_ms"]  for s in seq["steps"]] for seq in seqs], dtype=float)
    _has_frozen = not np.all(np.isnan(frozen_l))
    _has_d      = not np.all(np.isnan(d_l))
    _has_m      = not np.all(np.isnan(m_l))

    def _band(ax, arr, color, label, linestyle="-", lw=2.0):
        with np.errstate(all="ignore"):
            mean = np.nanmean(arr, axis=0)
        valid = ~np.isnan(mean)
        if not valid.any():
            return
        ax.plot(steps[valid], mean[valid], color=color, linewidth=lw,
                linestyle=linestyle, label=label)

    fig, axes = plt.subplots(2, 1, figsize=(10, 8), sharex=True)

    # ── Panel 1: hub selection frequency heatmap ─────────────────────────────
    # hub_freq[node, step] = fraction of sequences where this node was hub
    ax1 = axes[0]
    hub_freq = np.zeros((n_nodes, n_steps))
    for seq in seqs:
        for s in seq["steps"]:
            h = s.get("hub_node")
            if h is not None and 0 <= h < n_nodes:
                hub_freq[h, s["step"]] += 1.0
    hub_freq /= n_seqs

    import matplotlib.colors as _mcolors
    _cmap_hub = _mcolors.LinearSegmentedColormap.from_list("hub_white_red", ["white", "#C62828"])
    im = ax1.imshow(hub_freq, aspect="auto", origin="lower",
                    cmap=_cmap_hub, vmin=0, vmax=1,
                    extent=[-0.5, n_steps - 0.5, -0.5, n_nodes - 0.5],
                    interpolation="nearest")
    fig.colorbar(im, ax=ax1, fraction=0.03, pad=0.02,
                 label="Hub selection frequency\n(fraction of repetitions)")
    ax1.set_ylabel("Node ID")
    ax1.set_yticks(range(n_nodes))
    ax1.yaxis.set_tick_params(labelsize=7)
    ax1.set_title(f"{net_name}  –  {n_nodes} nodes, {n_links} links")
    ax1.grid(False)

    # ── Panel 2: frozen vs adaptive SPARL latency ─────────────────────────────
    ax2 = axes[1]
    _band(ax2, rl_l,     "#1f77b4", "SPARL adaptive",     lw=2.2)
    if _has_frozen:
        _band(ax2, frozen_l, "#aec7e8", "SPARL frozen (step-0 plan)",
              linestyle="--", lw=1.8)
    if _has_d:
        _band(ax2, d_l,  "#d62728", "DiSNet",  linestyle="-.",  lw=1.6)
    if _has_m:
        _band(ax2, m_l,  "#ff7f0e", "MoDNN",   linestyle=":",   lw=1.6)

    ax2.set_ylabel("Latency (ms)")
    ax2.set_xlabel("Step")
    ax2.set_xticks(steps[::tick_step])
    ax2.legend(fontsize=8)
    ax2.grid(alpha=0.3)

    fig.tight_layout()
    out_path = plot_dir / "adaptation" / f"{net_name}.png"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight", dpi=90)
    plt.close(fig)


def main_sparl(
    model_path: str,
    run_id:          str  = "K1",
    topology_tag:    str  = "rgg",
    num_sequences:   int  = 10,
    num_steps:       int  = 50,
    warmup_steps:    int  = 0,
    frozen_warmup:   int  = 0,
    seed:            int  = SEED,
    device:          str  = DEVICE,
    use_offline:     bool = False,
    eval_small:      bool = True,
    eval_ood_size:   bool = True,
    eval_large:      bool = True,
    run_baselines:      bool = True,
    run_disnet:         bool = True,
    run_modnn:          bool = True,
    ensplit_checkpoint: Optional[str] = None,
    networks_dir:       Optional[Path] = None,
    plot_dir:          Optional[Path] = None,
    save_json:         Optional[str]  = None,
) -> Dict:
    """Load a SPARL checkpoint and run dynamic sequence evaluation.

    Small graphs (≤10 nodes): SPARL + DiSNet + MoDNN at each step (30 s timeout).
    OOD-size graphs (11–19 nodes): tries baselines with 10 s timeout, gives up
      after 3 consecutive failures per sequence — captures the N where baselines
      become intractable without stalling the full run.
    Large graphs (≥20 nodes): SPARL only (DiSNet path-search is exponential).
    """
    set_seed(seed)

    ckpt_path = Path(model_path)
    if not ckpt_path.exists():
        logger.error("Checkpoint not found: %s", ckpt_path)
        return {}

    # ── Resolve network directory and internal file tag ───────────────────
    # All topology families have held-out test files named varnet_Nnodes_test_XX.txt.
    # Training used topology-tagged files (varnet_Nnodes_rgg_XX.txt etc.).
    # Always use tag="test" here so evaluation is on unseen networks.
    _dir_map = {
        "ba":  VARIABLE_NETWORKS_DIR,
        "rgg": VARIABLE_NETWORKS_DIR.parent / "variable_networks_rgg",
        "ws":  VARIABLE_NETWORKS_DIR.parent / "variable_networks_ws",
        "er":  VARIABLE_NETWORKS_DIR.parent / "variable_networks_er",
    }
    _file_tag   = "test"
    _default_dir = _dir_map.get(topology_tag,
                                VARIABLE_NETWORKS_DIR.parent / f"variable_networks_{topology_tag}")

    if networks_dir is None:
        networks_dir = _default_dir
    networks_dir = Path(networks_dir)
    if not networks_dir.exists():
        logger.error("Networks directory not found: %s", networks_dir)
        return {}

    # ── Resolve output dirs ────────────────────────────────────────────────
    if plot_dir is None:
        plot_dir = PLOT_DIR / f"eval_SPARL_{run_id}_{topology_tag}"
    plot_dir = Path(plot_dir)

    # ── Load model ─────────────────────────────────────────────────────────
    ref_env  = SplitEnv(num_nodes=MAX_NODES, use_offline_profiles=False, seed=seed)
    obs_d    = ref_env.observation_space.shape[0]
    raw_ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    state_dict = raw_ckpt["model"] if isinstance(raw_ckpt, dict) and "model" in raw_ckpt else raw_ckpt
    ac = build_model(obs_d, ref_env.spec_action)
    ac.load_state_dict(state_dict)
    ac = ac.to(device)
    ac.eval()

    ckpt_obs_dim = raw_ckpt.get("obs_dim") if isinstance(raw_ckpt, dict) else None
    logger.info(
        "Loaded SPARL-%s  obs_dim=%d  ckpt.obs_dim=%s  params=%d",
        run_id, obs_d, ckpt_obs_dim,
        sum(p.numel() for p in ac.parameters() if p.requires_grad),
    )

    # ── Collect network paths ──────────────────────────────────────────────
    small_paths: List[Path] = []
    large_paths:    List[Path] = []
    ood_size_paths: List[Path] = []

    if eval_small:
        small_paths = get_variable_network_paths(
            networks_dir, sizes=VARIABLE_TRAIN_SIZES, split="train", tag=_file_tag
        )
    if eval_ood_size:
        # N=11–19: not covered by "train" (n>10) or "test" (n<20) split filters.
        # Pass split="ood_size" so neither filter applies; sizes kwarg does the work.
        ood_size_paths = get_variable_network_paths(
            networks_dir, sizes=list(range(11, 20)), split="ood_size", tag=_file_tag
        )
    if eval_large:
        large_paths = get_variable_network_paths(
            networks_dir, sizes=VARIABLE_TEST_SIZES, split="test", tag=_file_tag
        )

    logger.info(
        "Topology '%s': %d small (3–10n) + %d OOD-size (11–19n) + %d large (20n)",
        topology_tag, len(small_paths), len(ood_size_paths), len(large_paths),
    )

    # ── Evaluate ───────────────────────────────────────────────────────────
    # Each tuple: (path, run_baselines, do_disnet, do_modnn,
    #              baseline_timeout_s, max_consec_failures)
    # DiSNet/MoDNN are exponential in N — skip them for large networks.
    # EnSplit (brute-force O(1) or DDQN forward pass) runs at all sizes.
    network_results: Dict[str, Dict] = {}

    all_paths = (
        [(p, True, True,  True,  _BASELINE_TIMEOUT_S, 999) for p in small_paths]
        + [(p, True, False, False, _BASELINE_TIMEOUT_S, 999) for p in ood_size_paths]
        + [(p, True, False, False, _BASELINE_TIMEOUT_S, 999) for p in large_paths]
    )

    for net_path, do_baselines, do_disnet, do_modnn, bl_timeout, bl_max_fail in all_paths:
        net_name = net_path.stem
        try:
            node_profiles, link_profiles = generate_profiles_from_disnet_graph(
                str(net_path), max_bandwidth_cap=DISNET_BW_CAP,
            )
        except Exception as exc:
            logger.warning("Skipping %s: %s", net_name, exc)
            continue

        num_nodes = len(node_profiles)
        env = SplitEnv(
            num_nodes=num_nodes,
            max_chunks=num_nodes,
            use_offline_profiles=use_offline,
            seed=seed,
            inject_node_profiles=node_profiles,
            inject_link_profiles=link_profiles,
            use_bg_load=True,          # MMPP always on for SPARL evaluation
        )

        rec = evaluate_one_network(
            ac, env,
            num_sequences=num_sequences,
            num_steps=num_steps,
            warmup_steps=warmup_steps,
            frozen_warmup=frozen_warmup,
            run_baselines=do_baselines and run_baselines,
            run_disnet=run_disnet and do_disnet,
            run_modnn=run_modnn and do_modnn,
            device=device,
            baseline_timeout_s=bl_timeout,
            max_consecutive_baseline_failures=bl_max_fail,
            ensplit_checkpoint=ensplit_checkpoint,
        )
        rec["net_name"]  = net_name
        rec["num_nodes"] = num_nodes

        # ── Per-network formatted output ───────────────────────────────────
        rl_ms   = rec["rl_mean_lat_ms"]
        rl_conn = rec["rl_mean_lat_ms_conn"]
        d_ms    = rec["disnet_mean_lat_ms"]
        m_ms    = rec["modnn_mean_lat_ms"]
        e_ms    = rec.get("ensplit_mean_lat_ms")
        cr      = rec["connectivity_rate"] or 0.0

        split = "TEST (in-dist)" if num_nodes in VARIABLE_TRAIN_SIZES else "TEST (OOD size)"
        print(f"\n  {net_name}  ({num_nodes} nodes)  [{split}]")
        print(f"    SPARL:     {rl_ms/1000:.4f} s  ({rl_ms:.2f} ms)"
              f"  [conn={cr*100:.0f}%"
              + (f"  conn_lat={rl_conn:.1f} ms" if rl_conn is not None else "")
              + "]")

        if d_ms is not None:
            imp_d = (d_ms - rl_ms) / d_ms * 100.0
            beat_d = "✓ BETTER" if rl_ms < d_ms else "✗ WORSE"
            print(f"    DiSNet:    {d_ms/1000:.4f} s  ({d_ms:.2f} ms)  [live]")
            print(f"    vs DiSNet: {imp_d:+.1f}%  [{beat_d}]")

        if m_ms is not None:
            imp_m = (m_ms - rl_ms) / m_ms * 100.0
            beat_m = "✓ BETTER" if rl_ms < m_ms else "✗ WORSE"
            print(f"    MoDNN:     {m_ms/1000:.4f} s  ({m_ms:.2f} ms)  [live]")
            print(f"    vs MoDNN:  {imp_m:+.1f}%  [{beat_m}]")

        if e_ms is not None:
            imp_e = (e_ms - rl_ms) / e_ms * 100.0
            beat_e = "✓ BETTER" if rl_ms < e_ms else "✗ WORSE"
            print(f"    EnSplit:   {e_ms/1000:.4f} s  ({e_ms:.2f} ms)  [live]")
            print(f"    vs EnSplit: {imp_e:+.1f}%  [{beat_e}]")

        network_results[net_name] = rec

    # ── Aggregate ──────────────────────────────────────────────────────────
    size_summary = _aggregate_by_size(network_results)
    curves       = _step_curves(network_results)

    # ── Summary table ──────────────────────────────────────────────────────
    print("\n" + "=" * 72)
    print(f"  SPARL-{run_id} [{topology_tag.upper()}]  –  Summary by node size")
    print(f"  {'n':>2}  {'SPARL':>9}  {'DiSNet':>9}  {'MoDNN':>9}  {'EnSplit':>9}"
          f"  {'wD':>4}  {'wM':>4}  {'wE':>4}  {'conn':>4}")
    print("  " + "-" * 68)
    for n, s in sorted(size_summary.items()):
        rl  = f"{s['rl_mean']:7.1f} ms"
        d   = f"{s['disnet_mean']:7.1f} ms"      if s["disnet_mean"]               is not None else "      n/a"
        m   = f"{s['modnn_mean']:7.1f} ms"        if s["modnn_mean"]                is not None else "      n/a"
        e   = f"{s.get('ensplit_mean'):7.1f} ms"  if s.get("ensplit_mean")          is not None else "      n/a"
        wd  = f"{s['rl_beat_disnet_conn']:4.0f}%"      if s["rl_beat_disnet_conn"]           is not None else " n/a"
        wm  = f"{s['rl_beat_modnn_conn']:4.0f}%"       if s.get("rl_beat_modnn_conn")        is not None else " n/a"
        we  = f"{s.get('rl_beat_ensplit_conn'):4.0f}%" if s.get("rl_beat_ensplit_conn")       is not None else " n/a"
        cr  = f"{s['connectivity_rate']*100:4.0f}%"    if s["connectivity_rate"]             is not None else " n/a"
        print(f"  {n:2d}  {rl}  {d}  {m}  {e}  {wd}  {wm}  {we}  {cr}")

    beaten_d = sum(
        1 for r in network_results.values()
        if r["disnet_mean_lat_ms"] is not None and r["rl_mean_lat_ms"] < r["disnet_mean_lat_ms"]
    )
    total_with_d = sum(1 for r in network_results.values() if r["disnet_mean_lat_ms"] is not None)
    beaten_m = sum(
        1 for r in network_results.values()
        if r["modnn_mean_lat_ms"] is not None and r["rl_mean_lat_ms"] < r["modnn_mean_lat_ms"]
    )
    total_with_m = sum(1 for r in network_results.values() if r["modnn_mean_lat_ms"] is not None)

    print()
    if total_with_d:
        mark = "★" if beaten_d == total_with_d else " "
        print(f"  {mark} SPARL beats DiSNet on {beaten_d}/{total_with_d} networks")
    if total_with_m:
        mark = "★" if beaten_m == total_with_m else " "
        print(f"  {mark} SPARL beats MoDNN  on {beaten_m}/{total_with_m} networks")
    beaten_e = sum(
        1 for r in network_results.values()
        if r.get("ensplit_mean_lat_ms") is not None and r["rl_mean_lat_ms"] < r["ensplit_mean_lat_ms"]
    )
    total_with_e = sum(1 for r in network_results.values() if r.get("ensplit_mean_lat_ms") is not None)
    if total_with_e:
        mark = "★" if beaten_e == total_with_e else " "
        print(f"  {mark} SPARL beats EnSplit on {beaten_e}/{total_with_e} networks")
    print("=" * 72)

    # ── Save JSON ──────────────────────────────────────────────────────────
    output = {
        "run_id":          run_id,
        "topology_tag":    topology_tag,
        "model_path":      str(ckpt_path),
        "num_sequences":   num_sequences,
        "num_steps":       num_steps,
        "warmup_steps":    warmup_steps,
        "frozen_warmup":   frozen_warmup,
        "obs_dim":         obs_d,
        "networks":        network_results,
        "size_summary":    {str(k): v for k, v in size_summary.items()},
        "step_curves":     curves,
    }
    if save_json:
        save_path = Path(save_json)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        with open(save_path, "w") as f:
            json.dump(output, f, indent=2)
        logger.info("Results saved → %s", save_path)

    # ── Plot ───────────────────────────────────────────────────────────────
    if network_results:
        plot_sparl_results(
            size_summary=size_summary,
            step_curves=curves,
            network_results=network_results,
            plot_dir=plot_dir,
            run_id=run_id,
            topology_tag=topology_tag,
        )
        # Per-network dynamics: node load + link BW + latency, all sequences overlaid
        for net_name, rec in network_results.items():
            plot_network_dynamics(net_name, rec, plot_dir)
            plot_split_adaptation(net_name, rec, plot_dir)

    return output


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(
        description="Dynamic multi-sequence SPARL evaluator",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--model", type=str, required=True,
                   help="Path to sparl_best.pt or sparl_final.pt checkpoint.")
    p.add_argument("--run-id", type=str, default="K1",
                   help="Run identifier (used in output directory names).")
    p.add_argument("--topology-tag", type=str, default="rgg",
                   choices=["rgg", "ba", "ws", "er", "test"],
                   help="Which topology family to evaluate.")
    p.add_argument("--num-sequences", type=int, default=10,
                   help="Number of independent trajectories per network.")
    p.add_argument("--num-steps", type=int, default=50,
                   help="Steps per trajectory — both Markov chains advance at each step.")
    p.add_argument("--warmup-steps", type=int, default=0,
                   help="G-E/MMPP advances after reset() before adaptive SPARL recording; ~10 reaches steady-state.")
    p.add_argument("--frozen-warmup", type=int, default=0,
                   help="G-E/MMPP advances before frozen baseline takes its step-0 snapshot (default 0 = pristine all-GOOD state).")
    p.add_argument("--networks-dir", type=str, default=None,
                   help="Override topology directory (auto-inferred from --topology-tag).")
    p.add_argument("--save-json", type=str, default=None,
                   help="Save full results to this JSON file.")
    p.add_argument("--plot-dir", type=str, default=None,
                   help="Output directory for plots (auto-named if omitted).")
    p.add_argument("--seed", type=int, default=SEED)
    p.add_argument("--device", type=str, default=DEVICE)
    p.add_argument("--offline", action="store_true",
                   help="Use offline layer profiles.")
    p.add_argument("--no-baselines", action="store_true", default=False,
                   help="Skip all baselines (faster; RL-only evaluation).")
    p.add_argument("--no-disnet", action="store_true", default=False,
                   help="Skip DiSNet baseline only.")
    p.add_argument("--no-modnn", action="store_true", default=False,
                   help="Skip MoDNN baseline only.")
    p.add_argument("--ensplit-checkpoint", type=str, default=None,
                   help="Path to ensplit_best.pt; if omitted, brute-force optimal split is used.")
    p.add_argument("--no-small", action="store_true", default=False,
                   help="Skip 3–10-node evaluation.")
    p.add_argument("--no-ood-size", action="store_true", default=False,
                   help="Skip 11–19-node OOD-size evaluation.")
    p.add_argument("--no-large", action="store_true", default=False,
                   help="Skip 20-node evaluation.")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    main_sparl(
        model_path=args.model,
        run_id=args.run_id,
        topology_tag=args.topology_tag,
        num_sequences=args.num_sequences,
        num_steps=args.num_steps,
        warmup_steps=args.warmup_steps,
        frozen_warmup=args.frozen_warmup,
        seed=args.seed,
        device=args.device,
        use_offline=args.offline,
        eval_small=not args.no_small,
        eval_ood_size=not args.no_ood_size,
        eval_large=not args.no_large,
        run_baselines=not args.no_baselines,
        run_disnet=not args.no_disnet,
        run_modnn=not args.no_modnn,
        ensplit_checkpoint=args.ensplit_checkpoint,
        networks_dir=Path(args.networks_dir) if args.networks_dir else None,
        plot_dir=Path(args.plot_dir) if args.plot_dir else None,
        save_json=args.save_json,
    )
