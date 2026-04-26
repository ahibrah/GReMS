"""PPO training loop for the split-inference RL agent."""

import argparse
from collections import deque
from typing import Dict, List, Optional

try:
    import wandb as _wandb
    _WANDB_AVAILABLE = True
except ImportError:
    _WANDB_AVAILABLE = False

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from config import (
    CHECKPOINT_DIR,
    DEVICE,
    DISNET_BW_CAP,
    DISNET_PAPER_BW_CAP,
    DISNET_GRAPH_PATHS,
    NUM_ROLLOUT_STEPS,
    PPO_BATCH_SIZE,
    PPO_CLIP_EPS,
    PPO_ENTROPY_COEFF,
    PPO_EPOCHS,
    PPO_GAMMA,
    PPO_GAE_LAMBDA,
    PPO_LR,
    PPO_MAX_GRAD_NORM,
    PPO_VALUE_COEFF,
    SEED,
    TOTAL_TIMESTEPS,
    LOG_INTERVAL,
    VARIABLE_NET_BEST_PATH,
    VARIABLE_NET_FINAL_PATH,
    VARIABLE_NETWORKS_DIR,
    VARIABLE_TRAIN_SIZES,
    CONN_PENALTY_START,
    CONN_PENALTY_END,
    CONN_PENALTY_WARMUP_STEPS,
)
from environment import SplitEnv
# model.py (MLP) is kept for reference only; GNN is the active architecture.
from gnn_model import build_model
from utils import set_seed, setup_logging

logger = setup_logging("train", log_file="train.log")


# ─────────────────────────────────────────────────
# Rollout buffer
# ─────────────────────────────────────────────────

class RolloutBuffer:
    """Buffer for multi-step MDP rollouts with GAE advantage estimation."""

    def __init__(self):
        self.obs: List[np.ndarray] = []
        self.actions: List[np.ndarray] = []
        self.log_probs: List[float] = []
        self.rewards: List[float] = []
        self.values: List[float] = []
        self.dones: List[float] = []   # 1.0 if episode ended at this step

    def store(self, obs, action, log_prob, reward, value, done: bool):
        self.obs.append(obs)
        self.actions.append(action)
        self.log_probs.append(log_prob)
        self.rewards.append(reward)
        self.values.append(value)
        self.dones.append(float(done))

    def get(self, device: str = "cpu", last_value: float = 0.0):
        """Return tensors for PPO update using GAE(γ, λ)."""
        obs_t  = torch.as_tensor(np.array(self.obs),       dtype=torch.float32, device=device)
        act_t  = torch.as_tensor(np.array(self.actions),   dtype=torch.long,    device=device)
        logp_t = torch.as_tensor(np.array(self.log_probs), dtype=torch.float32, device=device)

        rewards = np.array(self.rewards, dtype=np.float64)
        values  = np.array(self.values,  dtype=np.float64)
        dones   = np.array(self.dones,   dtype=np.float64)
        T = len(rewards)

        # GAE computation (handles episode boundaries via done masking)
        advantages = np.zeros(T, dtype=np.float64)
        gae = 0.0
        for t in reversed(range(T)):
            next_non_terminal = 1.0 - dones[t]
            next_value = last_value if t == T - 1 else values[t + 1]
            next_value = next_value * next_non_terminal   # zero at episode end
            delta = rewards[t] + PPO_GAMMA * next_value - values[t]
            gae = delta + PPO_GAMMA * PPO_GAE_LAMBDA * next_non_terminal * gae
            advantages[t] = gae

        returns = advantages + values

        adv_t = torch.as_tensor(advantages, dtype=torch.float32, device=device)
        ret_t = torch.as_tensor(returns,    dtype=torch.float32, device=device)

        # Normalise advantages for stable policy gradient
        adv_t = (adv_t - adv_t.mean()) / (adv_t.std() + 1e-8)

        return obs_t, act_t, logp_t, adv_t, ret_t

    def clear(self):
        self.obs.clear()
        self.actions.clear()
        self.log_probs.clear()
        self.rewards.clear()
        self.values.clear()
        self.dones.clear()

    def __len__(self):
        return len(self.obs)


# ─────────────────────────────────────────────────
# PPO update
# ─────────────────────────────────────────────────

def ppo_update(
    ac: nn.Module,
    optimizer: optim.Optimizer,
    obs: torch.Tensor,
    actions: torch.Tensor,
    old_log_probs: torch.Tensor,
    advantages: torch.Tensor,
    returns: torch.Tensor,
    clip_eps: float = PPO_CLIP_EPS,
    entropy_coeff: float = PPO_ENTROPY_COEFF,
    value_coeff: float = PPO_VALUE_COEFF,
    max_grad_norm: float = PPO_MAX_GRAD_NORM,
    epochs: int = PPO_EPOCHS,
    batch_size: int = PPO_BATCH_SIZE,
) -> Dict[str, float]:
    """Run PPO clipped-objective updates; return dict of mean losses."""
    n = obs.size(0)
    total_pg_loss = 0.0
    total_v_loss = 0.0
    total_ent = 0.0
    num_updates = 0

    # Normalise returns so the value-loss MSE is scale-invariant.
    # Without this, a single degenerate rollout (reward ≪ normal) causes an
    # enormous value-loss spike that blows up the value function and then the
    # policy — the root cause of the H2/G2 policy collapse at ~700–900k steps.
    # Advantages are already normalised in buffer.get(); this normalises the
    # target separately so the two remain consistent.
    returns = (returns - returns.mean()) / (returns.std() + 1e-6)

    for _ in range(epochs):
        indices = np.arange(n)
        np.random.shuffle(indices)

        for start in range(0, n, batch_size):
            end = start + batch_size
            idx = indices[start:end]

            mb_obs = obs[idx]
            mb_act = actions[idx]
            mb_old_lp = old_log_probs[idx]
            mb_adv = advantages[idx]
            mb_ret = returns[idx]

            new_lp, entropy, values = ac.evaluate(mb_obs, mb_act)

            # Policy loss (clipped surrogate)
            ratio = torch.exp(new_lp - mb_old_lp)
            surr1 = ratio * mb_adv
            surr2 = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * mb_adv
            pg_loss = -torch.min(surr1, surr2).mean()

            # Value loss
            v_loss = nn.functional.mse_loss(values, mb_ret)

            # Entropy bonus
            ent_loss = -entropy.mean()

            loss = pg_loss + value_coeff * v_loss + entropy_coeff * ent_loss

            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(ac.parameters(), max_grad_norm)
            optimizer.step()

            total_pg_loss += pg_loss.item()
            total_v_loss += v_loss.item()
            total_ent += entropy.mean().item()
            num_updates += 1

    return {
        "policy_loss": total_pg_loss / max(num_updates, 1),
        "value_loss": total_v_loss / max(num_updates, 1),
        "entropy": total_ent / max(num_updates, 1),
    }


# ─────────────────────────────────────────────────
# Main training loop
# ─────────────────────────────────────────────────

def train(
    total_timesteps: int = TOTAL_TIMESTEPS,
    rollout_steps: int = NUM_ROLLOUT_STEPS,
    lr: float = PPO_LR,
    seed: int = SEED,
    device: str = DEVICE,
    use_offline_profiles: bool = False,
    all_networks: bool = False,
    variable_networks: bool = False,
    topology_models: List[str] = None,
    log_interval: int = LOG_INTERVAL,
    wandb_project: str = "",
    wandb_run_name: str = "",
    entropy_coeff: float = PPO_ENTROPY_COEFF,
    clip_eps: float = PPO_CLIP_EPS,
    batch_size: int = PPO_BATCH_SIZE,
    best_model_path: str = "",
    final_model_path: str = "",
    resume_path: str = "",
    resume_step: int = 0,
    eval_interval: int = 0,
    use_bg_load: bool = True,
    large_graph_size: int = 7,
    ppo_epochs: int = PPO_EPOCHS,
) -> nn.Module:
    """Train the PPO agent. Pass --variable-networks or --all-networks; saves best checkpoint."""
    set_seed(seed)

    # ── Build environment(s) ──
    if variable_networks:
        # One env per training network; aggregate encoder generalises across topologies.
        from profiling import generate_profiles_from_disnet_graph
        from generate_variable_networks import get_variable_network_paths

        _active_topos = topology_models if topology_models else ["ba"]
        # Map each topology model to its network directory
        _topo_dir_map = {"ba": VARIABLE_NETWORKS_DIR}
        for _tm in _active_topos:
            if _tm != "ba":
                _topo_dir_map[_tm] = VARIABLE_NETWORKS_DIR.parent / f"variable_networks_{_tm}"

        # Load training paths per topology.
        # BA training files are untagged: varnet_10nodes_0.txt  → tag=""
        # Non-BA files carry the model name as tag: varnet_10nodes_ws_0.txt → tag="ws"
        _paths_by_topo: Dict[str, list] = {}
        for _tm in _active_topos:
            _tdir = _topo_dir_map[_tm]
            _train_tag = "" if _tm == "ba" else _tm
            _paths = get_variable_network_paths(
                directory=_tdir,
                sizes=VARIABLE_TRAIN_SIZES,
                split="train",
                tag=_train_tag,
            )
            if not _paths:
                raise RuntimeError(
                    f"No training networks found in {_tdir} for topology '{_tm}'. "
                    "Run generate_variable_networks.py first."
                )
            _paths_by_topo[_tm] = _paths
            logger.info("Topology '%s': %d training networks in %s", _tm, len(_paths), _tdir)

        envs = []
        # Track index ranges per topology for balanced sampling
        _topo_env_ranges: Dict[str, tuple] = {}
        global_idx = 0
        for _tm in _active_topos:
            _start = len(envs)
            for net_path in _paths_by_topo[_tm]:
                node_profiles, link_profiles = generate_profiles_from_disnet_graph(
                    str(net_path),
                    max_bandwidth_cap=DISNET_BW_CAP,
                )
                num_nodes = len(node_profiles)
                env = SplitEnv(
                    num_nodes=num_nodes,
                    max_chunks=num_nodes,
                    use_offline_profiles=use_offline_profiles,
                    seed=seed,
                    inject_node_profiles=node_profiles,
                    inject_link_profiles=link_profiles,
                    network_id=global_idx,
                    use_bg_load=use_bg_load,
                )
                envs.append(env)
                global_idx += 1
            _topo_env_ranges[_tm] = (_start, len(envs))
        assert len(envs) > 0
        logger.info(
            "Mixed-topology training: %d networks across %d topology families %s",
            len(envs), len(_active_topos), _active_topos,
        )

        ref_env = envs[0]
        best_path = VARIABLE_NET_BEST_PATH
        final_path = VARIABLE_NET_FINAL_PATH

    elif all_networks:
        # One env per DiSNet network, cycled each rollout
        from profiling import generate_profiles_from_disnet_graph
        envs = []
        for net_idx, net_path in enumerate(DISNET_GRAPH_PATHS):
            if not net_path.exists():
                logger.warning("Network %s not found, skipping.", net_path)
                continue
            node_profiles, link_profiles = generate_profiles_from_disnet_graph(
                str(net_path),
                max_bandwidth_cap=DISNET_PAPER_BW_CAP,  # 15 Mbit/s – paper conditions
            )
            num_nodes = len(node_profiles)
            env = SplitEnv(
                num_nodes=num_nodes,
                max_chunks=num_nodes,
                use_offline_profiles=use_offline_profiles,
                seed=seed,
                inject_node_profiles=node_profiles,
                inject_link_profiles=link_profiles,
                network_id=net_idx,
                use_bg_load=use_bg_load,
            )
            envs.append(env)
        assert len(envs) > 0, "No DiSNet networks found!"
        logger.info("Multi-network training: %d networks", len(envs))

        ref_env = envs[0]
        ckpt_dir = CHECKPOINT_DIR / "all_networks"
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        best_path = ckpt_dir / "ppo_best.pt"
        final_path = ckpt_dir / "ppo_final.pt"

    else:
        raise ValueError("Specify --variable-networks or --all-networks.")

    # Optional output-path overrides allow side-by-side experiments without clobbering defaults.
    if best_model_path:
        best_path = CHECKPOINT_DIR / best_model_path
        best_path.parent.mkdir(parents=True, exist_ok=True)
    if final_model_path:
        final_path = CHECKPOINT_DIR / final_model_path
        final_path.parent.mkdir(parents=True, exist_ok=True)

    # ── Periodic seen-performance evaluation setup ──
    # Every _eval_interval steps we run deterministic rollouts on a FIXED
    # validation set drawn once from the training envs.  Using a fixed set
    # eliminates sampling noise so the learning curve only reflects genuine
    # policy improvement (no spike artefacts from different random draws).
    # eval_interval=0 → auto (every ~500k steps, at least every 10 rollouts).
    if eval_interval > 0:
        _eval_interval = eval_interval
    else:
        _eval_interval = max(rollout_steps * 100, 500_000)
    _eval_episodes  = 5   # deterministic rollouts per fixed env; more reps → stable mean
    _eval_fixed_seed = 2025  # seed for fixed src/dst during eval resets

    # Build fixed validation set: up to 15 envs per node-size per topology,
    # using a seeded RNG so the same envs are chosen on every run/resume.
    _eval_rng = np.random.default_rng(seed=42)
    _eval_fixed_by_topo: Dict[str, list] = {}
    _EVAL_PER_SIZE = 15  # envs per node-size bucket per topology family (was 5)

    _eval_ranges = (
        _topo_env_ranges.items()
        if variable_networks and topology_models
        else [("ba", (0, len(envs)))]
    )
    for _tm, (_s, _e) in _eval_ranges:
        # Group env indices by num_nodes for size-stratified sampling
        _size_buckets: Dict[int, list] = {}
        for _i in range(_s, _e):
            _nn = getattr(envs[_i], "num_nodes", 0)
            _size_buckets.setdefault(_nn, []).append(_i)
        _fixed_idxs = []
        for _nn in sorted(_size_buckets):
            _bucket = _size_buckets[_nn]
            _pick = _eval_rng.choice(
                _bucket,
                size=min(_EVAL_PER_SIZE, len(_bucket)),
                replace=False,
            )
            _fixed_idxs.extend(_pick.tolist())
        _eval_fixed_by_topo[_tm] = [envs[_i] for _i in _fixed_idxs]
        logger.info(
            "Fixed eval set '%s': %d envs across %d node-sizes",
            _tm, len(_eval_fixed_by_topo[_tm]), len(_size_buckets),
        )

    _curve_csv_path      = best_path.parent / "learning_curve.csv"
    _curve_header_written = _curve_csv_path.exists()
    _next_eval_step      = _eval_interval  # corrected after resume below

    def _truncate_curve_csv(up_to_step: int):
        """Remove rows with step > up_to_step from the learning curve CSV so that
        a resume does not create duplicate step entries."""
        if not _curve_csv_path.exists():
            return
        import csv as _csv
        with open(_curve_csv_path, "r", newline="") as _rf:
            reader = _csv.DictReader(_rf)
            kept = [r for r in reader if int(r["step"]) <= up_to_step]
            fieldnames = reader.fieldnames
        if fieldnames is None:
            return
        with open(_curve_csv_path, "w", newline="") as _wf:
            writer = _csv.DictWriter(_wf, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(kept)
        logger.info("learning_curve.csv truncated to step<=%d (%d rows kept)",
                    up_to_step, len(kept))

    # ── Model ──
    obs_d = ref_env.observation_space.shape[0]
    ac = build_model(obs_d, ref_env.spec_action).to(device)
    logger.info("Model: GNNActorCritic  obs_dim=%d  params=%d",
                obs_d, sum(p.numel() for p in ac.parameters() if p.requires_grad))
    optimizer = optim.Adam(ac.parameters(), lr=lr)

    buffer = RolloutBuffer()
    best_reward = -float("inf")
    reward_history  = deque(maxlen=100)
    latency_history = deque(maxlen=100)
    hub_history     = deque(maxlen=100)
    distinct_history = deque(maxlen=100)
    groups_history  = deque(maxlen=100)
    load_history    = deque(maxlen=100)   # mean ρ per episode (MMPP)
    frac_high_history = deque(maxlen=100) # fraction of nodes in HIGH state

    global_step = 0
    rollout_count = 0

    # ── Resume from checkpoint ──
    latest_path = best_path.parent / "ppo_latest.pt"
    _resume = resume_path or (str(latest_path) if latest_path.exists() else "")
    if _resume:
        _ckpt = torch.load(_resume, map_location=device, weights_only=False)
        # ppo_latest.pt is a full dict; best.pt / final.pt are bare state_dicts.
        if isinstance(_ckpt, dict) and "model" in _ckpt:
            ac.load_state_dict(_ckpt["model"])
            optimizer.load_state_dict(_ckpt["optimizer"])
            global_step   = _ckpt.get("global_step", 0)
            rollout_count = _ckpt.get("rollout_count", 0)
            best_reward   = _ckpt.get("best_reward", -float("inf"))
        else:
            # Bare state_dict (best.pt / final.pt) — restore weights only.
            ac.load_state_dict(_ckpt)
            if resume_step:
                global_step   = resume_step
                rollout_count = resume_step // rollout_steps
                logger.warning("Checkpoint is a bare state_dict. Resuming weights only; "
                               "step counter set to --resume-step=%d.", resume_step)
            else:
                logger.warning("Checkpoint is a bare state_dict (no optimizer state). "
                               "Resuming weights only; step counter resets to 0. "
                               "Pass --resume-step to preserve progress.")
        logger.info("Resumed from %s  (step=%d, best_reward=%.4f)", _resume, global_step, best_reward)
        # Trim the CSV so future evals don't duplicate already-recorded steps.
        _truncate_curve_csv(global_step)
        _curve_header_written = _curve_csv_path.exists()
        # Advance _next_eval_step past the already-completed steps so eval
        # doesn't fire on every rollout immediately after resuming.
        while _next_eval_step <= global_step:
            _next_eval_step += _eval_interval
    rollout_eps: list = []
    n_envs = len(envs)

    # Per-env state tracking for multi-step episodes.
    # True = this env needs a reset before the next step.
    _env_obs:  List[Optional[np.ndarray]] = [None] * n_envs
    _env_done: List[bool]                 = [True] * n_envs

    # ── Env-index → topology family lookup ──
    # Built from _topo_env_ranges when doing mixed training; falls back to "ba".
    _env_topo: List[str] = ["ba"] * n_envs
    if variable_networks and topology_models:
        for _tm, (_s, _e) in _topo_env_ranges.items():
            for _i in range(_s, _e):
                _env_topo[_i] = _tm

    # ── Topology-balanced + size-weighted sampling ──
    # When training on multiple topology families, assign equal total weight to
    # each family (balanced), then within each family give large graphs (n≥7) 2×
    # the weight of small graphs (size-weighted).
    # With a single topology family this reduces to the original size weighting.
    _env_weights = np.zeros(len(envs), dtype=np.float64)
    _n_topos = len(_topo_env_ranges) if variable_networks and topology_models else 1
    for _tm, (_s, _e) in (_topo_env_ranges.items() if variable_networks and topology_models
                          else [("ba", (0, len(envs)))]):
        _slice_weights = np.array(
            [2.0 if getattr(envs[i], "num_nodes", 0) >= large_graph_size else 1.0
             for i in range(_s, _e)],
            dtype=np.float64,
        )
        # Normalise within topology so each family contributes 1/_n_topos of total weight
        _slice_weights /= _slice_weights.sum() * _n_topos
        _env_weights[_s:_e] = _slice_weights
    logger.info(
        "Env sampling: %d topologies × %d envs each (approx); n<%d w=1, n≥%d w=2 within family",
        _n_topos, len(envs) // max(_n_topos, 1), large_graph_size, large_graph_size,
    )

    logger.info("Starting PPO training  |  timesteps=%d  rollout=%d  lr=%.1e  envs=%d",
                total_timesteps, rollout_steps, lr, n_envs)

    # ── W&B initialisation ──
    _use_wandb = _WANDB_AVAILABLE and bool(wandb_project)
    if _use_wandb:
        try:
            _wandb.init(
                project=wandb_project,
                name=wandb_run_name or None,
                config={
                    "total_timesteps": total_timesteps,
                    "rollout_steps": rollout_steps,
                    "lr": lr,
                    "seed": seed,
                    "n_envs": n_envs,
                    "ppo_clip_eps": PPO_CLIP_EPS,
                    "ppo_epochs": PPO_EPOCHS,
                    "ppo_batch_size": PPO_BATCH_SIZE,
                    "ppo_entropy_coeff": entropy_coeff,
                    "ppo_clip_eps_runtime": clip_eps,
                    "connectivity_penalty_beta": 10.0,
                    "vsplit_bonus": 5.0,
                    "node_util_bonus": 2.0,
                    "mode": "variable_networks" if variable_networks else "all_networks",
                },
            )
            logger.info("W&B run started: %s/%s", wandb_project, _wandb.run.name)
        except Exception as e:
            logger.warning("W&B init failed (%s) – continuing without W&B.", e)
            _use_wandb = False

    while global_step < total_timesteps:
        # ── Linear LR annealing ──
        frac = 1.0 - global_step / total_timesteps
        cur_lr = lr * frac
        for pg in optimizer.param_groups:
            pg["lr"] = cur_lr

        # ── Curriculum connectivity penalty annealing ──
        # Ramps linearly from CONN_PENALTY_START → CONN_PENALTY_END over the
        # first CONN_PENALTY_WARMUP_STEPS, then holds at END.
        conn_beta = CONN_PENALTY_START + (CONN_PENALTY_END - CONN_PENALTY_START) * min(
            1.0, global_step / CONN_PENALTY_WARMUP_STEPS
        )
        for _env in envs:
            _env.connectivity_penalty_beta = conn_beta

        # ── Collect rollout ──
        buffer.clear()
        rollout_eps = []
        _last_next_obs = None
        _last_done     = True
        for _ in range(rollout_steps):
            env_idx = np.random.choice(n_envs, p=_env_weights)
            env = envs[env_idx]
            _topo_name = _env_topo[env_idx]

            # Reset this env if its last episode has ended
            if _env_done[env_idx]:
                _env_obs[env_idx], _ = env.reset()

            obs   = _env_obs[env_idx]
            obs_t = torch.as_tensor(obs, dtype=torch.float32, device=device)
            action, log_prob, value = ac.act(obs_t)

            next_obs, reward, terminated, truncated, info = env.step(action.cpu().numpy())
            done = terminated or truncated

            buffer.store(
                obs,
                action.cpu().numpy(),
                log_prob.item(),
                reward,
                value.item(),
                done,
            )

            _env_done[env_idx] = done
            _env_obs[env_idx]  = next_obs
            _last_next_obs     = next_obs
            _last_done         = done

            reward_history.append(reward)
            latency_history.append(info["latency_ms"])
            hub_history.append(info.get("hub_node", -1))
            distinct_history.append(info.get("num_distinct_nodes", 0))
            load_history.append(info.get("mean_node_load", 0.0))
            frac_high_history.append(info.get("frac_high_load", 0.0))
            n_active_groups = sum(1 for gs in info.get("group_sizes", []) if gs > 0)
            groups_history.append(n_active_groups)

            # ── Per-episode summary (only at episode end) ──
            if done:
                _g_sizes = info.get("group_sizes", [])
                _chunks  = info.get("chunks", [])
                _assign  = info.get("assignment", [])
                _workers = sorted(set(
                    w
                    for g, gs in enumerate(_g_sizes) if gs > 0
                    for w in (_assign[g][: _chunks[g]] if g < len(_assign) and g < len(_chunks) else [])
                ))
                rollout_eps.append({
                    "hub":     info.get("hub_node", -1),
                    "workers": _workers,
                    "groups":  sum(1 for gs in _g_sizes if gs > 0),
                    "lat_ms":  info.get("latency_ms", 0.0),
                    "reward":  reward,
                    "n_total": info.get("num_nodes", "?"),
                    "net_id":  info.get("network_id", "?"),
                    "topo":    _topo_name,
                    "g_sizes": _g_sizes,
                    "chunks":  info.get("chunks", []),
                    "assign":  info.get("assignment", []),
                    "nb":      info.get("node_util_bonus", 0.0),
                    "vb":      info.get("vsplit_bonus", 0.0),
                    "mp":      info.get("memory_penalty", 0.0),
                    "conn_p":  info.get("conn_penalty", 0.0),
                    # Path/hub diagnostic info
                    "src":        info.get("src_node", -1),
                    "dst":        info.get("dst_node", -1),
                    "path":       list(info.get("path_nodes", [])),
                    "hub_scores": info.get("hub_scores_norm", np.array([])),
                })

            global_step += 1

        # ── Bootstrap value for GAE (V of state after last collected step) ──
        if _last_done or _last_next_obs is None:
            _last_value = 0.0
        else:
            with torch.no_grad():
                _last_obs_t = torch.as_tensor(
                    _last_next_obs, dtype=torch.float32, device=device
                )
                _, _, _lv = ac.act(_last_obs_t)
                _last_value = _lv.item()

        # ── PPO update ──
        obs_b, act_b, logp_b, adv_b, ret_b = buffer.get(device, _last_value)
        losses = ppo_update(
            ac,
            optimizer,
            obs_b,
            act_b,
            logp_b,
            adv_b,
            ret_b,
            clip_eps=clip_eps,
            entropy_coeff=entropy_coeff,
            batch_size=batch_size,
            epochs=ppo_epochs,
        )

        rollout_count += 1

        # ── Logging ──
        mean_rew    = np.mean(reward_history)
        mean_lat    = np.mean(latency_history)
        mean_dist   = np.mean(distinct_history)
        mean_groups = np.mean(groups_history) if groups_history else 0.0
        vsplit_rate = float(np.mean([g > 1 for g in groups_history])) if groups_history else 0.0
        mean_load   = float(np.mean(load_history)) if load_history else 0.0
        frac_high   = float(np.mean(frac_high_history)) if frac_high_history else 0.0

        # ── W&B logging (every rollout, not gated by log_interval) ──
        if _use_wandb:
            _wandb.log({
                "rollout/mean_reward":       mean_rew,
                "rollout/mean_latency_ms":   mean_lat,
                "rollout/mean_groups":        mean_groups,
                "rollout/vsplit_rate_pct":    vsplit_rate * 100,
                "rollout/mean_distinct_nodes": mean_dist,
                "rollout/mean_node_load":     mean_load,
                "rollout/frac_high_load_pct": frac_high * 100,
                "train/policy_loss":          losses["policy_loss"],
                "train/value_loss":           losses["value_loss"],
                "train/entropy":              losses["entropy"],
                "train/learning_rate":        cur_lr,
                "train/best_reward":          best_reward,
                "train/conn_penalty_beta":    conn_beta,
            }, step=global_step)

        if rollout_count % log_interval == 0 or global_step >= total_timesteps:
            # ── Header line ──
            warns = []
            if vsplit_rate == 0.0:
                warns.append("NO-VSPLIT")
            if len(set(list(hub_history)[-20:])) == 1 and len(hub_history) >= 20:
                warns.append(f"HUB-FIXED={list(hub_history)[-1]}")
            warn_str = "  ⚠ " + " ".join(warns) if warns else ""
            logger.info(
                "step=%-7d  rollout=%-4d │ rew=%-7.2f lat=%-8.1fms │ "
                "grp=%.1f(%.0f%%vsplit) nodes=%.1f │ load=%.2f(%.0f%%hi) │ "
                "pg=%.3f v=%.3f H=%.1f%s",
                global_step, rollout_count,
                mean_rew, mean_lat,
                mean_groups, vsplit_rate * 100, mean_dist,
                mean_load, frac_high * 100,
                losses["policy_loss"], losses["value_loss"], losses["entropy"],
                warn_str,
            )

            # ── Episode table (last ≤10 episodes) ──
            sample = rollout_eps[-10:]
            if sample:
                logger.info(
                    "  %4s %2s %4s  G  %7s  %6s  %4s %4s %5s %4s │ split-plan",
                    "net", "N", "hub", "lat(ms)", "rew", "nb", "vb", "mp", "topo",
                )
                for ep in sample:
                    hub_s = ep["hub"]
                    hub_flag = "★" if hub_s in ep["workers"] else " "
                    # Build compact split-plan string
                    g_sizes = ep["g_sizes"]
                    chunks  = ep["chunks"]
                    assign  = ep["assign"]
                    active  = [(g, gs) for g, gs in enumerate(g_sizes) if gs > 0]
                    if len(active) == 1:
                        # Single group: just show workers
                        g, gs = active[0]
                        nc = chunks[g] if g < len(chunks) else 1
                        wk = sorted(set(assign[g][:nc])) if g < len(assign) else []
                        plan = f"{wk}×{gs}L"
                    else:
                        # Multiple groups: "L1-K→[w]|LK+1-M→[w]"
                        cum = 0
                        parts = []
                        for g, gs in active:
                            nc = chunks[g] if g < len(chunks) else 1
                            wk = sorted(set(assign[g][:nc])) if g < len(assign) else []
                            parts.append(f"L{cum+1}-{cum+gs}→{wk}")
                            cum += gs
                        plan = " | ".join(parts)
                    conn_flag = " ✗conn" if ep.get("conn_p", 0) > 0 else ""
                    logger.info(
                        "  %4s %2s %3s%s  %d  %7.1f  %+6.2f  %4.2f %4.2f %5.2f %4s │ %s%s",
                        ep["net_id"], ep["n_total"],
                        hub_s, hub_flag,
                        ep["groups"], ep["lat_ms"], ep["reward"],
                        ep["nb"], ep["vb"], ep.get("mp", 0.0),
                        ep.get("topo", "ba"),
                        plan, conn_flag,
                    )
                    # ── Path and hub-candidate annotation ──
                    _hub_sc = ep.get("hub_scores", [])
                    if len(_hub_sc) > 0:
                        ranked = sorted(enumerate(_hub_sc), key=lambda x: -x[1])[:3]
                        top_hubs = " ".join(f"n{i}={v:.2f}" for i, v in ranked if v > 0.01)
                    else:
                        top_hubs = "n/a"
                    path_str = "->".join(str(p) for p in ep.get("path", []))
                    logger.info(
                        "    src->dst=%s->%s  path=[%s]  top-hubs=[%s]",
                        ep.get("src", "?"), ep.get("dst", "?"), path_str, top_hubs,
                    )

        # ── Periodic seen-performance evaluation ──
        if global_step >= _next_eval_step:
            _next_eval_step += _eval_interval
            ac.eval()
            _row: Dict[str, float] = {"step": global_step}

            for _tm, _fixed_envs in _eval_fixed_by_topo.items():
                _lats = []
                for _ep_idx, _env in enumerate(_fixed_envs):
                    for _rep in range(_eval_episodes):
                        # Fixed seed per (env, episode) → identical src/dst every eval
                        _obs, _ = _env.reset(seed=_eval_fixed_seed + _ep_idx * _eval_episodes + _rep)
                        _obs_t = torch.as_tensor(_obs, dtype=torch.float32, device=device)
                        _act, _, _ = ac.act(_obs_t, deterministic=True)
                        _, _, _, _, _info = _env.step(_act.cpu().numpy())
                        _lats.append(_info["latency_ms"])
                _row[f"seen_lat_ms_{_tm}"] = float(np.mean(_lats))
            _row["seen_lat_ms_all"] = float(np.mean([
                v for k, v in _row.items()
                if k.startswith("seen_lat_ms_") and k != "seen_lat_ms_all"
            ]))

            ac.train()

            # Write to CSV
            import csv as _csv
            with open(_curve_csv_path, "a", newline="") as _cf:
                _writer = _csv.DictWriter(_cf, fieldnames=sorted(_row.keys()))
                if not _curve_header_written:
                    _writer.writeheader()
                    _curve_header_written = True
                _writer.writerow(_row)

            # Log to W&B
            if _use_wandb:
                _wandb.log({f"eval/{k}": v for k, v in _row.items() if k != "step"},
                           step=global_step)

            logger.info(
                "  [eval] step=%d  seen_lat=%.1f ms %s",
                global_step, _row["seen_lat_ms_all"],
                "  ".join(f"{k.replace('seen_lat_ms_','')[:3]}={v:.0f}" for k, v in _row.items()
                           if k.startswith("seen_lat_ms_") and k != "seen_lat_ms_all"),
            )

        # ── Checkpoint ──
        if mean_rew > best_reward:
            best_reward = mean_rew
            torch.save({
                "model":         ac.state_dict(),
                "optimizer":     optimizer.state_dict(),
                "global_step":   global_step,
                "rollout_count": rollout_count,
                "best_reward":   best_reward,
                "model_arch":    "gnn",
            }, best_path)
            logger.info("  ✓ New best model saved (reward=%.4f)", best_reward)

        # ── Periodic latest checkpoint (every 50 rollouts) for resume support ──
        if rollout_count % 50 == 0:
            torch.save({
                "model":        ac.state_dict(),
                "optimizer":    optimizer.state_dict(),
                "global_step":  global_step,
                "rollout_count": rollout_count,
                "best_reward":  best_reward,
                "model_arch":   "gnn",
            }, latest_path)

    # Final save
    torch.save({
        "model":         ac.state_dict(),
        "optimizer":     optimizer.state_dict(),
        "global_step":   global_step,
        "rollout_count": rollout_count,
        "best_reward":   best_reward,
        "model_arch":    "gnn",
    }, final_path)
    logger.info("Training complete.  Final model → %s", final_path)

    if _use_wandb:
        _wandb.finish()

    return ac


# ──────────────────────────────────────────────────
# CLI
# ──────────────────────────────────────────────────

def parse_args():
    parser = argparse.ArgumentParser(description="Train PPO split-inference agent")
    parser.add_argument("--timesteps", type=int, default=TOTAL_TIMESTEPS)
    parser.add_argument("--rollout", type=int, default=NUM_ROLLOUT_STEPS)
    parser.add_argument("--lr", type=float, default=PPO_LR)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--device", type=str, default=DEVICE)
    parser.add_argument("--offline", action="store_true",
                        help="Use offline profiling data (must exist)")
    parser.add_argument("--all-networks", action="store_true",
                        help="Train on all 4 DiSNet networks (cycling each rollout)")
    parser.add_argument("--variable-networks", action="store_true",
                        help="Train on variable-topology networks (3/5/7/10 nodes); "
                             "checkpoint saved to checkpoints/variable_networks/")
    parser.add_argument("--topology-models", nargs="+", default=None,
                        choices=["ba", "ws", "rgg", "er"],
                        help="Topology families to train on (default: ba only). "
                             "Use 'ba ws rgg er' for fully mixed training. "
                             "Training files must exist in variable_networks_{model}/ dirs.")
    parser.add_argument("--log-interval", type=int, default=LOG_INTERVAL,
                        help="Log every N rollouts (default: %(default)d). Use 1 for max detail.")
    parser.add_argument("--wandb-project", type=str, default="",
                        help="W&B project name. Leave empty to disable W&B logging.")
    parser.add_argument("--wandb-run-name", type=str, default="",
                        help="W&B run display name (optional).")
    parser.add_argument("--batch-size", type=int, default=PPO_BATCH_SIZE,
                        help="PPO mini-batch size (default: %(default)s).")
    parser.add_argument("--entropy-coeff", type=float, default=PPO_ENTROPY_COEFF,
                        help="PPO entropy coefficient override (default: config value).")
    parser.add_argument("--clip-eps", type=float, default=PPO_CLIP_EPS,
                        help="PPO clip epsilon override (default: config value).")
    parser.add_argument("--best-model-path", type=str, default="",
                        help="Checkpoint path relative to checkpoints/ (optional override).")
    parser.add_argument("--final-model-path", type=str, default="",
                        help="Final model path relative to checkpoints/ (optional override).")
    parser.add_argument("--resume", type=str, default="",
                        help="Path to a ppo_latest.pt checkpoint to resume training from.")
    parser.add_argument("--resume-step", type=int, default=0,
                        help="Override starting global_step when resuming from a bare state_dict "
                             "checkpoint (best.pt / final.pt). Has no effect when resuming from "
                             "a full ppo_latest.pt checkpoint (step is read from the file).")
    parser.add_argument("--eval-interval", type=int, default=0,
                        help="Steps between seen-performance evaluations (0 = auto ~500k). "
                             "Set to e.g. 10000 for smoke tests.")
    parser.add_argument("--no-bg-load", action="store_true", default=False,
                        help="Disable MMPP background compute load (current_load=0, slowdown=1). "
                             "Use when resuming pre-MMPP checkpoints to keep reward signal consistent.")
    parser.add_argument("--large-graph-size", type=int, default=7,
                        help="Minimum node count to receive 2× sampling weight (default: 7). "
                             "Lower to 6 to include n=6 graphs in the large-graph boost.")
    parser.add_argument("--ppo-epochs", type=int, default=PPO_EPOCHS,
                        help="PPO update epochs per rollout (default: %(default)s). "
                             "Increase to 8 to extract more signal from noisy large-graph samples.")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    train(
        total_timesteps=args.timesteps,
        rollout_steps=args.rollout,
        lr=args.lr,
        seed=args.seed,
        device=args.device,
        use_offline_profiles=args.offline,
        all_networks=args.all_networks,
        variable_networks=args.variable_networks,
        topology_models=args.topology_models,
        log_interval=args.log_interval,
        wandb_project=args.wandb_project,
        wandb_run_name=args.wandb_run_name,
        entropy_coeff=args.entropy_coeff,
        clip_eps=args.clip_eps,
        batch_size=args.batch_size,
        best_model_path=args.best_model_path,
        final_model_path=args.final_model_path,
        resume_path=args.resume,
        resume_step=args.resume_step,
        eval_interval=args.eval_interval,
        use_bg_load=not args.no_bg_load,
        large_graph_size=args.large_graph_size,
        ppo_epochs=args.ppo_epochs,
    )
