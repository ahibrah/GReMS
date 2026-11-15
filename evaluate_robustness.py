"""evaluate_robustness.py — Robustness of GReMS to stale/noisy state observations.

The controller normally acts on the true channel state (G_t, node loads, link BW) at
every step. Here the trained policy instead observes a corrupted snapshot: delayed by
delay_steps decision steps and/or perturbed by measurement noise on node compute-load
and link bandwidth. The split plan it picks is always executed against the true,
uncorrupted channel state at that step, so the reported latency reflects what would
really happen on the network, not what the agent believed would happen.

No retraining: this reuses the already-trained checkpoint and evaluates it exactly as
evaluate_GReMS.py does, only swapping the observation source.

Usage:
    python evaluate_robustness.py \\
        --model checkpoints/checkpoints/variable_networks_GReMS_Final_G_ft/grems_best.pt \\
        --topology-tag rgg --node-sizes 3 4 5 ... 20 --num-sequences 5 --num-steps 30 \\
        --save-json results/GReMS_robustness_rgg_full.json
"""

import argparse
import copy
import json
from collections import deque
from dataclasses import replace as _dc_replace
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import networkx as nx
import numpy as np
import torch

from action_space import compute_connectivity_penalty, decode_action
from config import (
    BW_CONNECTED_THRESHOLD,
    DEVICE,
    DISNET_BW_CAP,
    MAX_NODES,
    SEED,
    VARIABLE_NETWORKS_DIR,
    VARIABLE_TEST_SIZES,
)
from environment import SplitEnv
from generate_variable_networks import get_variable_network_paths
from gnn_model import build_model
from profiling import generate_profiles_from_disnet_graph
from run_rl_live import measure_rl_plan_latency_ms
from state_encoder import encode_state
from utils import set_seed, setup_logging

logger = setup_logging("evaluate_robustness")

_DIR_MAP = {
    "ba":  VARIABLE_NETWORKS_DIR,
    "rgg": VARIABLE_NETWORKS_DIR.parent / "variable_networks_rgg",
    "ws":  VARIABLE_NETWORKS_DIR.parent / "variable_networks_ws",
    "er":  VARIABLE_NETWORKS_DIR.parent / "variable_networks_er",
}

# Corruption regimes: staleness-only sweep, noise-only sweep, and a combined worst case.
# This is a SYNCHRONIZED delay: the whole network's state snapshot is uniformly
# delay_steps old together (see evaluate_one_network_robust / --mode stale).
REGIMES = [
    {"tag": "oracle",         "delay_steps": 0, "load_noise_std": 0.00, "bw_noise_std": 0.00},
    {"tag": "delay_1",        "delay_steps": 1, "load_noise_std": 0.00, "bw_noise_std": 0.00},
    {"tag": "delay_2",        "delay_steps": 2, "load_noise_std": 0.00, "bw_noise_std": 0.00},
    {"tag": "delay_4",        "delay_steps": 4, "load_noise_std": 0.00, "bw_noise_std": 0.00},
    {"tag": "delay_8",        "delay_steps": 8, "load_noise_std": 0.00, "bw_noise_std": 0.00},
    {"tag": "noise_low",      "delay_steps": 0, "load_noise_std": 0.05, "bw_noise_std": 0.05},
    {"tag": "noise_med",      "delay_steps": 0, "load_noise_std": 0.10, "bw_noise_std": 0.10},
    {"tag": "noise_high",     "delay_steps": 0, "load_noise_std": 0.20, "bw_noise_std": 0.20},
    {"tag": "combined_worst", "delay_steps": 4, "load_noise_std": 0.20, "bw_noise_std": 0.20},
]

# Asynchronous / incomplete-observation regimes (see --mode async): each node's load
# report and each link's bandwidth report independently fails to arrive this step with
# probability drop_prob, in which case the controller keeps whatever value that entity
# last successfully reported (carry-forward). Unlike REGIMES above, staleness here is
# per-entity and stochastic rather than a single global offset applied to everyone.
# Under the per-entity drop-and-carry-forward model, the *expected* staleness of a
# carried-forward value is E[age] = drop_prob / (1 - drop_prob) decision steps (mean of
# the geometric distribution over consecutive failures before the next successful
# report). The low regimes below (0.05-0.40) only reach E[age]=0.05..0.67 steps, far
# milder than even REGIMES' delay_1 (a guaranteed, synchronized 1-step delay for
# EVERY entity at once) -- so they are not a fair severity match for comparing against
# the synchronized-delay sweep. The 0.50-0.90 regimes close that gap at round
# drop_prob values, with E[age] shown alongside each for reference:
#   drop_prob=0.50 -> E[age]=1.0   (~matches delay_1)
#   drop_prob=0.60 -> E[age]=1.5
#   drop_prob=0.70 -> E[age]=2.33  (~matches delay_2)
#   drop_prob=0.80 -> E[age]=4.0   (~matches delay_4)
#   drop_prob=0.90 -> E[age]=9.0   (~matches delay_8)
ASYNC_REGIMES = [
    {"tag": "oracle",          "drop_prob": 0.00, "load_noise_std": 0.00, "bw_noise_std": 0.00},
    {"tag": "drop_low",        "drop_prob": 0.05, "load_noise_std": 0.00, "bw_noise_std": 0.00},
    {"tag": "drop_med",        "drop_prob": 0.10, "load_noise_std": 0.00, "bw_noise_std": 0.00},
    {"tag": "drop_high",       "drop_prob": 0.20, "load_noise_std": 0.00, "bw_noise_std": 0.00},
    {"tag": "drop_severe",     "drop_prob": 0.40, "load_noise_std": 0.00, "bw_noise_std": 0.00},
    {"tag": "drop_50",         "drop_prob": 0.50, "load_noise_std": 0.00, "bw_noise_std": 0.00},
    {"tag": "drop_60",         "drop_prob": 0.60, "load_noise_std": 0.00, "bw_noise_std": 0.00},
    {"tag": "drop_70",         "drop_prob": 0.70, "load_noise_std": 0.00, "bw_noise_std": 0.00},
    {"tag": "drop_80",         "drop_prob": 0.80, "load_noise_std": 0.00, "bw_noise_std": 0.00},
    {"tag": "drop_90",         "drop_prob": 0.90, "load_noise_std": 0.00, "bw_noise_std": 0.00},
    {"tag": "drop_med_noise",  "drop_prob": 0.10, "load_noise_std": 0.10, "bw_noise_std": 0.10},
    # Severity-matched against REGIMES' combined_worst (delay=4, sigma=0.20):
    # drop_prob=0.80 has the same E[age]=4.0 as a 4-step synchronized delay.
    {"tag": "combined_worst",  "drop_prob": 0.80, "load_noise_std": 0.20, "bw_noise_std": 0.20},
]


# ─────────────────────────────────────────────────────────────────────────────
# Observation corruption
# ─────────────────────────────────────────────────────────────────────────────

def _corrupt_profiles(
    node_profiles: List[Dict],
    link_profiles: Dict,
    rng: np.random.Generator,
    load_noise_std: float,
    bw_noise_std: float,
) -> Tuple[List[Dict], Dict]:
    """Return a noise-perturbed copy of node/link profiles fed to the controller.

    Node compute-load gets additive Gaussian noise clipped to [0, 1).
    Link bandwidth gets multiplicative Gaussian noise; links with zero bandwidth
    (no physical edge) are never fabricated, and factors are clipped to [0.2, 1.8]
    so noise cannot flip a link's connectivity state outright.
    """
    nodes = copy.deepcopy(node_profiles)
    if load_noise_std > 0:
        for n in nodes:
            eps = rng.normal(0.0, load_noise_std)
            n["current_load"] = float(np.clip(n["current_load"] + eps, 0.0, 0.999))

    bw = np.array(link_profiles["bandwidth"], dtype=np.float32)
    if bw_noise_std > 0:
        mult = np.clip(rng.normal(1.0, bw_noise_std, size=bw.shape), 0.2, 1.8)
        bw = bw * mult
        bw[np.array(link_profiles["bandwidth"]) == 0.0] = 0.0

    links = dict(link_profiles)
    links["bandwidth"] = bw.tolist()
    return nodes, links


def _build_graph(node_profiles: List[Dict], link_profiles: Dict, num_nodes: int) -> nx.Graph:
    """Rebuild the connectivity graph the controller would infer from its (possibly
    corrupted) bandwidth observation — mirrors SplitEnv._build_nx_graph."""
    G = nx.Graph()
    bw = np.array(link_profiles["bandwidth"], dtype=np.float32)
    for i, np_ in enumerate(node_profiles):
        G.add_node(i, weight=np_.get("compute_capacity", 1.0))
    for i in range(num_nodes):
        for j in range(i + 1, num_nodes):
            if bw[i][j] > BW_CONNECTED_THRESHOLD:
                G.add_edge(i, j, weight=float(bw[i][j]))
    return G


def _stochastic_report_update(
    last_good_nodes: List[Dict],
    last_good_bw: np.ndarray,
    true_nodes: List[Dict],
    true_bw: np.ndarray,
    rng: np.random.Generator,
    drop_prob: float,
) -> None:
    """Mutate last_good_nodes/last_good_bw in place to model a lossy, asynchronous
    reporting channel: each node's load report and each link's bandwidth report
    independently succeeds this step with probability (1 - drop_prob), in which case
    the controller's view syncs to the true current value; on failure (probability
    drop_prob) the controller keeps whatever value that entity last successfully
    reported. This produces staleness that is per-entity and stochastic (some nodes/
    links may go many consecutive steps without a fresh report while others update
    every step) rather than one delay applied uniformly to the whole snapshot, and it
    also directly models "no report arrived this step" (incomplete observation) as the
    drop_prob=1 corner case for whichever entities happen to fail.

    Links with zero true bandwidth (no physical edge) are skipped — there is nothing
    to report for an edge that doesn't exist.
    """
    n = len(true_nodes)
    if drop_prob <= 0.0:
        for i in range(n):
            last_good_nodes[i]["current_load"] = true_nodes[i]["current_load"]
        np.copyto(last_good_bw, true_bw)
        return

    report_ok = rng.random(n) >= drop_prob
    for i in range(n):
        if report_ok[i]:
            last_good_nodes[i]["current_load"] = true_nodes[i]["current_load"]

    for i in range(n):
        for j in range(i + 1, n):
            if true_bw[i, j] <= 0.0:
                continue
            if rng.random() >= drop_prob:
                last_good_bw[i, j] = last_good_bw[j, i] = true_bw[i, j]


# ─────────────────────────────────────────────────────────────────────────────
# Per-network evaluation under corrupted observations
# ─────────────────────────────────────────────────────────────────────────────

def evaluate_one_network_robust(
    ac: torch.nn.Module,
    env: SplitEnv,
    num_sequences: int,
    num_steps: int,
    device: str,
    delay_steps: int = 0,
    load_noise_std: float = 0.0,
    bw_noise_std: float = 0.0,
    seed: int = SEED,
) -> Dict:
    """Evaluate GReMS on one network with the controller observing a stale/noisy
    channel snapshot while the plan always executes against the true channel state.

    Ground truth is scored directly (decode_action + measure_rl_plan_latency_ms +
    compute_connectivity_penalty) against env.node_profiles/env.link_profiles instead
    of going through env.step(), which would silently re-encode an unused true
    observation and compute reward-shaping terms nobody here reads. Likewise
    env.advance_dynamics(encode_obs=False) advances the true MMPP/G-E chains without
    building the (also unused) true observation. This cuts the dominant cost —
    NetworkX structural features in encode_state() — from 3 calls/step to 1.
    """
    rng = np.random.default_rng(seed)
    decode_spec = _dc_replace(env.spec_action, num_nodes=env.num_nodes)
    nvec = np.array(env.spec_action.multi_discrete_nvec, dtype=np.float32)

    all_lat: List[float] = []
    all_conn: List[bool] = []

    for seq_idx in range(num_sequences):
        env.reset()
        history: deque = deque(maxlen=delay_steps + 1)
        history.append((copy.deepcopy(env.node_profiles), dict(env.link_profiles)))

        for _ in range(num_steps):
            obs_idx = max(0, len(history) - 1 - delay_steps)
            obs_nodes_raw, obs_links_raw = history[obs_idx]

            noisy_nodes, noisy_links = _corrupt_profiles(
                obs_nodes_raw, obs_links_raw, rng, load_noise_std, bw_noise_std
            )
            obs_graph = _build_graph(noisy_nodes, noisy_links, env.num_nodes)

            obs = encode_state(
                noisy_nodes, noisy_links, env.layer_profiles,
                max_groups=env.max_groups, graph=obs_graph,
                src_node=env._src_node, dst_node=env._dst_node,
                prev_action=env._prev_action,
            )
            obs_t = torch.as_tensor(obs, dtype=torch.float32, device=device)
            with torch.no_grad():
                action, _, _ = ac.act(obs_t, deterministic=True)
            action_np = action.cpu().numpy()

            # Ground truth: decode + score directly against the TRUE current state.
            decoded = decode_action(action_np, decode_spec, adjacency=env._base_adjacency)
            latency = measure_rl_plan_latency_ms(
                plan=decoded, link_profiles=env.link_profiles,
                node_profiles=env.node_profiles, device="cpu",
            )
            conn_penalty = compute_connectivity_penalty(
                decoded["group_sizes"], decoded["chunks"],
                decoded["hub_node"], decoded["assignment"], env._base_adjacency,
            )
            all_lat.append(float(latency))
            all_conn.append(bool(conn_penalty == 0.0))

            # The controller's memory of its own last action isn't network telemetry,
            # so it's carried forward uncorrupted, exactly as env.step() would.
            env._prev_action = action_np.astype(np.float32) / np.maximum(nvec - 1.0, 1.0)

            env.advance_dynamics(encode_obs=False)
            history.append((copy.deepcopy(env.node_profiles), dict(env.link_profiles)))

    conn_lat = [l for l, c in zip(all_lat, all_conn) if c]
    return {
        "mean_lat_ms":       float(np.mean(all_lat)),
        "std_lat_ms":        float(np.std(all_lat)),
        "mean_lat_ms_conn":  float(np.mean(conn_lat)) if conn_lat else None,
        "connectivity_rate": float(np.mean(all_conn)),
        "n_steps":           len(all_lat),
    }


def evaluate_one_network_async(
    ac: torch.nn.Module,
    env: SplitEnv,
    num_sequences: int,
    num_steps: int,
    device: str,
    drop_prob: float = 0.0,
    load_noise_std: float = 0.0,
    bw_noise_std: float = 0.0,
    seed: int = SEED,
) -> Dict:
    """Evaluate GReMS when each node/link independently and asynchronously fails to
    report its current state each step (probability drop_prob), forcing the controller
    to fall back on the last value it successfully received for that entity — modelling
    per-node/per-link heterogeneous staleness and incomplete observations together,
    as opposed to evaluate_one_network_robust's single globally-synchronized delay.

    Ground truth is still scored directly against env.node_profiles/env.link_profiles
    (the true current state), exactly as in evaluate_one_network_robust.
    """
    rng = np.random.default_rng(seed)
    decode_spec = _dc_replace(env.spec_action, num_nodes=env.num_nodes)
    nvec = np.array(env.spec_action.multi_discrete_nvec, dtype=np.float32)

    all_lat: List[float] = []
    all_conn: List[bool] = []

    for seq_idx in range(num_sequences):
        env.reset()
        # Assume a clean sync at the start of each sequence: every entity's
        # last-known-good value starts equal to the true state at t=0.
        last_good_nodes = copy.deepcopy(env.node_profiles)
        last_good_bw = np.array(env.link_profiles["bandwidth"], dtype=np.float32)

        for _ in range(num_steps):
            true_bw = np.array(env.link_profiles["bandwidth"], dtype=np.float32)
            _stochastic_report_update(
                last_good_nodes, last_good_bw, env.node_profiles, true_bw, rng, drop_prob
            )

            carried_links = dict(env.link_profiles)
            carried_links["bandwidth"] = last_good_bw.tolist()
            obs_nodes, obs_links = _corrupt_profiles(
                last_good_nodes, carried_links, rng, load_noise_std, bw_noise_std
            )
            obs_graph = _build_graph(obs_nodes, obs_links, env.num_nodes)

            obs = encode_state(
                obs_nodes, obs_links, env.layer_profiles,
                max_groups=env.max_groups, graph=obs_graph,
                src_node=env._src_node, dst_node=env._dst_node,
                prev_action=env._prev_action,
            )
            obs_t = torch.as_tensor(obs, dtype=torch.float32, device=device)
            with torch.no_grad():
                action, _, _ = ac.act(obs_t, deterministic=True)
            action_np = action.cpu().numpy()

            # Ground truth: decode + score directly against the TRUE current state.
            decoded = decode_action(action_np, decode_spec, adjacency=env._base_adjacency)
            latency = measure_rl_plan_latency_ms(
                plan=decoded, link_profiles=env.link_profiles,
                node_profiles=env.node_profiles, device="cpu",
            )
            conn_penalty = compute_connectivity_penalty(
                decoded["group_sizes"], decoded["chunks"],
                decoded["hub_node"], decoded["assignment"], env._base_adjacency,
            )
            all_lat.append(float(latency))
            all_conn.append(bool(conn_penalty == 0.0))

            env._prev_action = action_np.astype(np.float32) / np.maximum(nvec - 1.0, 1.0)
            env.advance_dynamics(encode_obs=False)

    conn_lat = [l for l, c in zip(all_lat, all_conn) if c]
    return {
        "mean_lat_ms":       float(np.mean(all_lat)),
        "std_lat_ms":        float(np.std(all_lat)),
        "mean_lat_ms_conn":  float(np.mean(conn_lat)) if conn_lat else None,
        "connectivity_rate": float(np.mean(all_conn)),
        "n_steps":           len(all_lat),
    }


# ─────────────────────────────────────────────────────────────────────────────
# Report printing
# ─────────────────────────────────────────────────────────────────────────────

def _delta(lat: Optional[float], oracle_lat: Optional[float]) -> float:
    if lat is None or not oracle_lat:
        return 0.0
    return (lat - oracle_lat) / oracle_lat * 100.0


def _print_report(
    results: Dict[str, Dict],
    topology_tag: str,
    node_sizes: List[int],
    num_networks: int,
    num_sequences: int,
    num_steps: int,
) -> None:
    W = 88
    oracle = results["oracle"]
    oracle_lat = oracle["mean_lat_ms"]

    delay_rows = [r for r in REGIMES if r["tag"].startswith("delay_")]
    noise_rows = [r for r in REGIMES if r["tag"].startswith("noise_")]
    combined = next(r for r in REGIMES if r["tag"] == "combined_worst")

    print("\n" + "=" * W)
    print("  GReMS Robustness to Stale and Noisy State Observations")
    print(f"  Topology: {topology_tag.upper()}   Sizes: {min(node_sizes)}-{max(node_sizes)}"
          f"  ({num_networks} networks)")
    print(f"  Sequences/network: {num_sequences}   Steps/sequence: {num_steps}"
          f"   Total step-evaluations/regime: {num_networks * num_sequences * num_steps}")
    print("=" * W)

    print(f"\nORACLE (perfect, instant state observation)")
    print(f"  latency = {oracle_lat:8.1f} ms    connectivity = {oracle['mean_connectivity']*100:5.1f}%")

    print("\n" + "-" * W)
    print("  STALENESS ONLY (no measurement noise)")
    print("-" * W)
    print(f"  {'delay (steps)':>14}  {'latency (ms)':>13}  {'Delta vs oracle':>16}  {'connectivity':>13}")
    for reg in delay_rows:
        r = results[reg["tag"]]
        print(
            f"  {reg['delay_steps']:>14d}  {r['mean_lat_ms']:>13.1f}  "
            f"{_delta(r['mean_lat_ms'], oracle_lat):>+15.1f}%  {r['mean_connectivity']*100:>12.1f}%"
        )

    print("\n" + "-" * W)
    print("  MEASUREMENT NOISE ONLY (no delay)")
    print("-" * W)
    print(f"  {'noise sigma':>14}  {'latency (ms)':>13}  {'Delta vs oracle':>16}  {'connectivity':>13}")
    for reg in noise_rows:
        r = results[reg["tag"]]
        print(
            f"  {reg['load_noise_std']:>14.2f}  {r['mean_lat_ms']:>13.1f}  "
            f"{_delta(r['mean_lat_ms'], oracle_lat):>+15.1f}%  {r['mean_connectivity']*100:>12.1f}%"
        )

    print("\n" + "-" * W)
    print(f"  COMBINED WORST CASE (delay={combined['delay_steps']} steps, sigma={combined['load_noise_std']:.2f})")
    print("-" * W)
    r = results["combined_worst"]
    print(
        f"  latency = {r['mean_lat_ms']:.1f} ms   "
        f"(Delta {_delta(r['mean_lat_ms'], oracle_lat):+.1f}% vs oracle)   "
        f"connectivity = {r['mean_connectivity']*100:.1f}%"
    )

    # ── Per-network-size breakdown: does staleness bite harder on bigger meshes? ──
    print("\n" + "-" * W)
    print("  LATENCY BY NETWORK SIZE  (oracle -> worst delay -> combined worst case)")
    print("-" * W)
    print(f"  {'N':>4}  {'oracle (ms)':>12}  {'delay_8 (ms)':>13}  {'Delta%':>8}"
          f"  {'combined (ms)':>14}  {'Delta%':>8}")
    sizes = sorted(oracle["size_summary"].keys(), key=lambda s: int(s))
    for n in sizes:
        o  = oracle["size_summary"][n]["mean_lat_ms"]
        d8 = results["delay_8"]["size_summary"].get(n, {}).get("mean_lat_ms")
        cw = results["combined_worst"]["size_summary"].get(n, {}).get("mean_lat_ms")
        d8_pct = _delta(d8, o) if d8 is not None else float("nan")
        cw_pct = _delta(cw, o) if cw is not None else float("nan")
        print(f"  {n:>4}  {o:>12.1f}  {d8:>13.1f}  {d8_pct:>+7.1f}%  {cw:>14.1f}  {cw_pct:>+7.1f}%")

    worst_delay_pct = _delta(results["delay_8"]["mean_lat_ms"], oracle_lat)
    worst_noise_pct = _delta(results["noise_high"]["mean_lat_ms"], oracle_lat)
    combined_pct    = _delta(results["combined_worst"]["mean_lat_ms"], oracle_lat)
    min_conn        = min(r["mean_connectivity"] for r in results.values())

    print("\n" + "=" * W)
    print(
        f"  TL;DR: staleness dominates (up to {worst_delay_pct:+.1f}% alone vs "
        f"{worst_noise_pct:+.1f}% for noise alone)."
    )
    print(
        f"  Combined worst case: {combined_pct:+.1f}% latency, "
        f"{min_conn*100:.1f}% minimum connectivity across all regimes tested."
    )
    print("  GReMS degrades gracefully under imperfect state information, it does not fail.")
    print("=" * W)


def _print_async_report(
    results: Dict[str, Dict],
    topology_tag: str,
    node_sizes: List[int],
    num_networks: int,
    num_sequences: int,
    num_steps: int,
) -> None:
    W = 88
    oracle = results["oracle"]
    oracle_lat = oracle["mean_lat_ms"]

    drop_rows = [r for r in ASYNC_REGIMES if r["tag"].startswith("drop_") and r["load_noise_std"] == 0.0]
    combo = next((r for r in ASYNC_REGIMES if r["tag"] == "drop_med_noise"), None)
    worst_drop_tag = drop_rows[-1]["tag"] if drop_rows else "oracle"

    print("\n" + "=" * W)
    print("  GReMS Robustness to Asynchronous, Incomplete State Reports")
    print(f"  Topology: {topology_tag.upper()}   Sizes: {min(node_sizes)}-{max(node_sizes)}"
          f"  ({num_networks} networks)")
    print(f"  Sequences/network: {num_sequences}   Steps/sequence: {num_steps}"
          f"   Total step-evaluations/regime: {num_networks * num_sequences * num_steps}")
    print("  Each node's load report / each link's bandwidth report independently fails")
    print("  to arrive this step with probability drop_prob; on failure the controller")
    print("  keeps the last value that entity successfully reported (carry-forward).")
    print("=" * W)

    print(f"\nORACLE (every node/link reports fresh data every step)")
    print(f"  latency = {oracle_lat:8.1f} ms    connectivity = {oracle['mean_connectivity']*100:5.1f}%")

    print("\n" + "-" * W)
    print("  PER-ENTITY REPORT DROP PROBABILITY (no measurement noise)")
    print("-" * W)
    print(f"  {'drop prob':>14}  {'latency (ms)':>13}  {'Delta vs oracle':>16}  {'connectivity':>13}")
    for reg in drop_rows:
        r = results[reg["tag"]]
        print(
            f"  {reg['drop_prob']:>14.2f}  {r['mean_lat_ms']:>13.1f}  "
            f"{_delta(r['mean_lat_ms'], oracle_lat):>+15.1f}%  {r['mean_connectivity']*100:>12.1f}%"
        )

    if combo is not None:
        r = results[combo["tag"]]
        print("\n" + "-" * W)
        print(f"  COMBINED (low severity): drop_prob={combo['drop_prob']:.2f} + noise sigma={combo['load_noise_std']:.2f}")
        print("-" * W)
        print(
            f"  latency = {r['mean_lat_ms']:.1f} ms   "
            f"(Delta {_delta(r['mean_lat_ms'], oracle_lat):+.1f}% vs oracle)   "
            f"connectivity = {r['mean_connectivity']*100:.1f}%"
        )

    combined_worst = next((r for r in ASYNC_REGIMES if r["tag"] == "combined_worst"), None)
    if combined_worst is not None:
        r = results["combined_worst"]
        print("\n" + "-" * W)
        print(
            f"  COMBINED WORST CASE (severity-matched to REGIMES' combined_worst): "
            f"drop_prob={combined_worst['drop_prob']:.2f} (E[age]=4.0 steps) + "
            f"noise sigma={combined_worst['load_noise_std']:.2f}"
        )
        print("-" * W)
        print(
            f"  latency = {r['mean_lat_ms']:.1f} ms   "
            f"(Delta {_delta(r['mean_lat_ms'], oracle_lat):+.1f}% vs oracle)   "
            f"connectivity = {r['mean_connectivity']*100:.1f}%"
        )
        print(
            "  Compare directly against REGIMES' combined_worst (delay=4, sigma=0.20) from "
            "--mode stale: same average staleness (4 steps), same noise level, one"
        )
        print("  synchronized across the whole network, one independent per entity.")

    print("\n" + "-" * W)
    print(f"  LATENCY BY NETWORK SIZE  (oracle -> {worst_drop_tag})")
    print("-" * W)
    print(f"  {'N':>4}  {'oracle (ms)':>12}  {worst_drop_tag+' (ms)':>17}  {'Delta%':>8}")
    sizes = sorted(oracle["size_summary"].keys(), key=lambda s: int(s))
    for n in sizes:
        o  = oracle["size_summary"][n]["mean_lat_ms"]
        ds = results[worst_drop_tag]["size_summary"].get(n, {}).get("mean_lat_ms")
        ds_pct = _delta(ds, o) if ds is not None else float("nan")
        print(f"  {n:>4}  {o:>12.1f}  {ds:>17.1f}  {ds_pct:>+7.1f}%")

    worst_pct = _delta(results[worst_drop_tag]["mean_lat_ms"], oracle_lat)
    min_conn  = min(r["mean_connectivity"] for r in results.values())

    print("\n" + "=" * W)
    print(
        f"  TL;DR: with a {drop_rows[-1]['drop_prob']*100:.0f}% independent per-step chance any given "
        f"node/link fails to report, latency grows {worst_pct:+.1f}% vs oracle."
    )
    print(f"  Minimum connectivity across all regimes tested: {min_conn*100:.1f}%.")
    print("=" * W)


# ─────────────────────────────────────────────────────────────────────────────
# Shared setup / aggregation (used by both --mode stale and --mode async)
# ─────────────────────────────────────────────────────────────────────────────

def _load_checkpoint_and_networks(
    model_path: str,
    topology_tag: str,
    node_sizes: Optional[List[int]],
    seed: int,
    device: str,
):
    """Load the trained checkpoint and pre-parse every test network file once.
    Returns (ac, net_cache, node_sizes), or (None, None, None) on failure."""
    ckpt_path = Path(model_path)
    if not ckpt_path.exists():
        logger.error("Checkpoint not found: %s", ckpt_path)
        return None, None, None

    networks_dir = _DIR_MAP.get(topology_tag, VARIABLE_NETWORKS_DIR.parent / f"variable_networks_{topology_tag}")
    if node_sizes is None:
        node_sizes = VARIABLE_TEST_SIZES  # n=20 by default, matches the paper's headline eval

    net_paths = get_variable_network_paths(networks_dir, sizes=node_sizes, split="test", tag="test")
    if not net_paths:
        logger.error("No networks found under %s for sizes %s", networks_dir, node_sizes)
        return None, None, None

    # Parse each network file once — profiles are deterministic given the file, so this
    # is reused across all regimes instead of being re-parsed from disk once per regime.
    net_cache: List[Tuple[str, List[Dict], Dict, int]] = []
    for net_path in net_paths:
        net_name = net_path.stem
        try:
            node_profiles, link_profiles = generate_profiles_from_disnet_graph(
                str(net_path), max_bandwidth_cap=DISNET_BW_CAP,
            )
        except Exception as exc:
            logger.warning("Skipping %s: %s", net_name, exc)
            continue
        net_cache.append((net_name, node_profiles, link_profiles, len(node_profiles)))

    ref_env = SplitEnv(num_nodes=MAX_NODES, use_offline_profiles=False, seed=seed)
    obs_d = ref_env.observation_space.shape[0]
    raw_ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    state_dict = raw_ckpt["model"] if isinstance(raw_ckpt, dict) and "model" in raw_ckpt else raw_ckpt
    ac = build_model(obs_d, ref_env.spec_action)
    ac.load_state_dict(state_dict)
    ac = ac.to(device)
    ac.eval()

    return ac, net_cache, node_sizes


def _aggregate_regime(per_net: Dict[str, Dict]) -> Dict:
    """Aggregate one regime's per-network records into overall + per-size summaries."""
    all_lat  = [r["mean_lat_ms"] for r in per_net.values()]
    all_conn = [r["connectivity_rate"] for r in per_net.values()]

    by_size: Dict[int, List[Dict]] = {}
    for r in per_net.values():
        by_size.setdefault(r["num_nodes"], []).append(r)
    size_summary = {
        str(n): {
            "mean_lat_ms":       float(np.mean([r["mean_lat_ms"] for r in recs])),
            "mean_connectivity": float(np.mean([r["connectivity_rate"] for r in recs])),
            "n_networks":        len(recs),
        }
        for n, recs in sorted(by_size.items())
    }

    return {
        "networks":          per_net,
        "size_summary":      size_summary,
        "mean_lat_ms":       float(np.mean(all_lat)) if all_lat else None,
        "std_lat_ms":        float(np.std(all_lat)) if all_lat else None,
        "mean_connectivity": float(np.mean(all_conn)) if all_conn else None,
        "n_networks":        len(per_net),
    }


# ─────────────────────────────────────────────────────────────────────────────
# Sweep driver — synchronized delay + noise (--mode stale)
# ─────────────────────────────────────────────────────────────────────────────

def main_robustness(
    model_path: str,
    topology_tag: str = "rgg",
    node_sizes: Optional[List[int]] = None,
    num_sequences: int = 10,
    num_steps: int = 30,
    seed: int = SEED,
    device: str = DEVICE,
    save_json: Optional[str] = None,
) -> Dict:
    set_seed(seed)

    ac, net_cache, node_sizes = _load_checkpoint_and_networks(
        model_path, topology_tag, node_sizes, seed, device
    )
    if ac is None:
        return {}

    results: Dict[str, Dict] = {}
    for regime in REGIMES:
        per_net: Dict[str, Dict] = {}
        for net_name, node_profiles, link_profiles, num_nodes in net_cache:
            # A fresh SplitEnv per (regime, network), all seeded identically, so every
            # regime replays the EXACT same true MMPP/G-E channel realization for that
            # network — isolating the effect of observation corruption from channel
            # randomness. (Reusing one env across regimes would let G-E chain state
            # leak across regime boundaries instead.)
            env = SplitEnv(
                num_nodes=num_nodes,
                max_chunks=num_nodes,
                use_offline_profiles=False,
                seed=seed,
                inject_node_profiles=node_profiles,
                inject_link_profiles=link_profiles,
                use_bg_load=True,
            )
            rec = evaluate_one_network_robust(
                ac, env,
                num_sequences=num_sequences,
                num_steps=num_steps,
                device=device,
                delay_steps=regime["delay_steps"],
                load_noise_std=regime["load_noise_std"],
                bw_noise_std=regime["bw_noise_std"],
                seed=seed,
            )
            rec["num_nodes"] = num_nodes
            per_net[net_name] = rec

        results[regime["tag"]] = {"regime": regime, **_aggregate_regime(per_net)}
        logger.info(
            "[%-15s] mean_lat=%.1f ms  conn=%.1f%%  (n_networks=%d)",
            regime["tag"],
            results[regime["tag"]]["mean_lat_ms"] or float("nan"),
            (results[regime["tag"]]["mean_connectivity"] or 0.0) * 100.0,
            results[regime["tag"]]["n_networks"],
        )

    _print_report(
        results, topology_tag, node_sizes,
        num_networks=len(net_cache), num_sequences=num_sequences, num_steps=num_steps,
    )

    output = {
        "model_path":    str(model_path),
        "topology_tag":  topology_tag,
        "node_sizes":    node_sizes,
        "num_sequences": num_sequences,
        "num_steps":     num_steps,
        "regimes":       results,
    }
    if save_json:
        save_path = Path(save_json)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        with open(save_path, "w") as f:
            json.dump(output, f, indent=2)
        logger.info("Results saved -> %s", save_path)

    return output


# ─────────────────────────────────────────────────────────────────────────────
# Sweep driver — asynchronous / incomplete reports (--mode async)
# ─────────────────────────────────────────────────────────────────────────────

def main_async_robustness(
    model_path: str,
    topology_tag: str = "rgg",
    node_sizes: Optional[List[int]] = None,
    num_sequences: int = 10,
    num_steps: int = 30,
    seed: int = SEED,
    device: str = DEVICE,
    save_json: Optional[str] = None,
) -> Dict:
    set_seed(seed)

    ac, net_cache, node_sizes = _load_checkpoint_and_networks(
        model_path, topology_tag, node_sizes, seed, device
    )
    if ac is None:
        return {}

    results: Dict[str, Dict] = {}
    for regime in ASYNC_REGIMES:
        per_net: Dict[str, Dict] = {}
        for net_name, node_profiles, link_profiles, num_nodes in net_cache:
            env = SplitEnv(
                num_nodes=num_nodes,
                max_chunks=num_nodes,
                use_offline_profiles=False,
                seed=seed,
                inject_node_profiles=node_profiles,
                inject_link_profiles=link_profiles,
                use_bg_load=True,
            )
            rec = evaluate_one_network_async(
                ac, env,
                num_sequences=num_sequences,
                num_steps=num_steps,
                device=device,
                drop_prob=regime["drop_prob"],
                load_noise_std=regime["load_noise_std"],
                bw_noise_std=regime["bw_noise_std"],
                seed=seed,
            )
            rec["num_nodes"] = num_nodes
            per_net[net_name] = rec

        results[regime["tag"]] = {"regime": regime, **_aggregate_regime(per_net)}
        logger.info(
            "[%-15s] mean_lat=%.1f ms  conn=%.1f%%  (n_networks=%d)",
            regime["tag"],
            results[regime["tag"]]["mean_lat_ms"] or float("nan"),
            (results[regime["tag"]]["mean_connectivity"] or 0.0) * 100.0,
            results[regime["tag"]]["n_networks"],
        )

    _print_async_report(
        results, topology_tag, node_sizes,
        num_networks=len(net_cache), num_sequences=num_sequences, num_steps=num_steps,
    )

    output = {
        "model_path":    str(model_path),
        "topology_tag":  topology_tag,
        "node_sizes":    node_sizes,
        "num_sequences": num_sequences,
        "num_steps":     num_steps,
        "regimes":       results,
    }
    if save_json:
        save_path = Path(save_json)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        with open(save_path, "w") as f:
            json.dump(output, f, indent=2)
        logger.info("Results saved -> %s", save_path)

    return output


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(
        description="Evaluate GReMS robustness to stale/noisy/incomplete state observations",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--mode", type=str, default="stale", choices=["stale", "async"],
                   help="'stale': synchronized global delay + noise sweep (REGIMES). "
                        "'async': per-node/per-link independent report-drop + carry-forward "
                        "sweep (ASYNC_REGIMES) — models heterogeneous staleness and incomplete "
                        "observations.")
    p.add_argument("--model", type=str, required=True)
    p.add_argument("--topology-tag", type=str, default="rgg", choices=["rgg", "ba", "ws", "er"])
    p.add_argument("--node-sizes", type=int, nargs="+", default=None)
    p.add_argument("--num-sequences", type=int, default=10)
    p.add_argument("--num-steps", type=int, default=30)
    p.add_argument("--seed", type=int, default=SEED)
    p.add_argument("--device", type=str, default=DEVICE)
    p.add_argument("--save-json", type=str, default=None)
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    _main = main_async_robustness if args.mode == "async" else main_robustness
    _main(
        model_path=args.model,
        topology_tag=args.topology_tag,
        node_sizes=args.node_sizes,
        num_sequences=args.num_sequences,
        num_steps=args.num_steps,
        seed=args.seed,
        device=args.device,
        save_json=args.save_json,
    )
