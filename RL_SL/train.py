"""PPO training loop for the split-inference RL agent."""

import argparse
from collections import deque
from typing import Dict, List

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
    """Simple buffer for one-step (bandit) rollouts."""

    def __init__(self):
        self.obs: List[np.ndarray] = []
        self.actions: List[np.ndarray] = []
        self.log_probs: List[float] = []
        self.rewards: List[float] = []
        self.values: List[float] = []

    def store(self, obs, action, log_prob, reward, value):
        self.obs.append(obs)
        self.actions.append(action)
        self.log_probs.append(log_prob)
        self.rewards.append(reward)
        self.values.append(value)

    def get(self, device: str = "cpu"):
        """Return tensors suitable for PPO update."""
        obs_t = torch.as_tensor(np.array(self.obs), dtype=torch.float32, device=device)
        act_t = torch.as_tensor(np.array(self.actions), dtype=torch.long, device=device)
        logp_t = torch.as_tensor(np.array(self.log_probs), dtype=torch.float32, device=device)
        rew_t = torch.as_tensor(np.array(self.rewards), dtype=torch.float32, device=device)
        val_t = torch.as_tensor(np.array(self.values), dtype=torch.float32, device=device)

        # Advantages (one-step: A = r - V)
        adv_t = rew_t - val_t
        # Normalise advantages
        adv_t = (adv_t - adv_t.mean()) / (adv_t.std() + 1e-8)

        # Returns (= rewards for one-step episodes)
        ret_t = rew_t

        return obs_t, act_t, logp_t, adv_t, ret_t

    def clear(self):
        self.obs.clear()
        self.actions.clear()
        self.log_probs.clear()
        self.rewards.clear()
        self.values.clear()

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
    log_interval: int = LOG_INTERVAL,
    wandb_project: str = "",
    wandb_run_name: str = "",
    entropy_coeff: float = PPO_ENTROPY_COEFF,
    clip_eps: float = PPO_CLIP_EPS,
    best_model_path: str = "",
    final_model_path: str = "",
    resume_path: str = "",
) -> nn.Module:
    """Train the PPO agent. Pass --variable-networks or --all-networks; saves best checkpoint."""
    set_seed(seed)

    # ── Build environment(s) ──
    if variable_networks:
        # One env per training network; aggregate encoder generalises across topologies.
        from profiling import generate_profiles_from_disnet_graph
        from generate_variable_networks import get_variable_network_paths

        train_paths = get_variable_network_paths(
            directory=VARIABLE_NETWORKS_DIR,
            sizes=VARIABLE_TRAIN_SIZES,
            split="train",
            tag="",        # exclude test-tagged files (varnet_Xnodes_test_N.txt)
        )
        if not train_paths:
            raise RuntimeError(
                f"No variable training networks found in {VARIABLE_NETWORKS_DIR}. "
                "Run generate_variable_networks.py first."
            )
        envs = []
        for net_idx, net_path in enumerate(train_paths):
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
                network_id=net_idx,     # unique ID for each variable network
            )
            envs.append(env)
        assert len(envs) > 0
        logger.info(
            "Variable-topology training: %d networks  sizes=%s",
            len(envs), VARIABLE_TRAIN_SIZES,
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

    global_step = 0
    rollout_count = 0

    # ── Resume from checkpoint ──
    latest_path = best_path.parent / "ppo_latest.pt"
    _resume = resume_path or (str(latest_path) if latest_path.exists() else "")
    if _resume:
        _ckpt = torch.load(_resume, map_location=device, weights_only=False)
        ac.load_state_dict(_ckpt["model"])
        optimizer.load_state_dict(_ckpt["optimizer"])
        global_step   = _ckpt.get("global_step", 0)
        rollout_count = _ckpt.get("rollout_count", 0)
        best_reward   = _ckpt.get("best_reward", -float("inf"))
        logger.info("Resumed from %s  (step=%d, best_reward=%.4f)", _resume, global_step, best_reward)
    rollout_eps: list = []
    n_envs = len(envs)

    # ── Weighted topology sampling: 2× weight for large graphs (7-10 nodes) ──
    # Uniform sampling underserves larger topologies (harder, equal exposure to
    # easy 3-6 node graphs). Doubling the weight for n≥7 roughly halves the
    # performance gap on 7-10 node test graphs.
    _env_weights = np.array(
        [2.0 if getattr(e, "num_nodes", 0) >= 7 else 1.0 for e in envs],
        dtype=np.float64,
    )
    _env_weights /= _env_weights.sum()
    logger.info(
        "Env sampling weights: %d envs with n<7 (w=1), %d envs with n≥7 (w=2)",
        int((_env_weights < _env_weights.max()).sum()),
        int((_env_weights >= _env_weights.max()).sum()),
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
        for _ in range(rollout_steps):
            env_idx = np.random.choice(n_envs, p=_env_weights)
            env = envs[env_idx]
            obs, _ = env.reset()
            obs_t = torch.as_tensor(obs, dtype=torch.float32, device=device)
            action, log_prob, value = ac.act(obs_t)

            _, reward, _, _, info = env.step(action.cpu().numpy())

            buffer.store(
                obs,
                action.cpu().numpy(),
                log_prob.item(),
                reward,
                value.item(),
            )
            reward_history.append(reward)
            latency_history.append(info["latency_ms"])
            hub_history.append(info.get("hub_node", -1))
            distinct_history.append(info.get("num_distinct_nodes", 0))
            n_active_groups = sum(1 for gs in info.get("group_sizes", []) if gs > 0)
            groups_history.append(n_active_groups)

            # ── Per-episode summary ──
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

        # ── PPO update ──
        obs_b, act_b, logp_b, adv_b, ret_b = buffer.get(device)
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
        )

        rollout_count += 1

        # ── Logging ──
        mean_rew    = np.mean(reward_history)
        mean_lat    = np.mean(latency_history)
        mean_dist   = np.mean(distinct_history)
        mean_groups = np.mean(groups_history) if groups_history else 0.0
        vsplit_rate = float(np.mean([g > 1 for g in groups_history])) if groups_history else 0.0

        # ── W&B logging (every rollout, not gated by log_interval) ──
        if _use_wandb:
            _wandb.log({
                "rollout/mean_reward":       mean_rew,
                "rollout/mean_latency_ms":   mean_lat,
                "rollout/mean_groups":        mean_groups,
                "rollout/vsplit_rate_pct":    vsplit_rate * 100,
                "rollout/mean_distinct_nodes": mean_dist,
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
                "grp=%.1f(%.0f%%vsplit) nodes=%.1f │ "
                "pg=%.3f v=%.3f H=%.1f%s",
                global_step, rollout_count,
                mean_rew, mean_lat,
                mean_groups, vsplit_rate * 100, mean_dist,
                losses["policy_loss"], losses["value_loss"], losses["entropy"],
                warn_str,
            )

            # ── Episode table (last ≤10 episodes) ──
            sample = rollout_eps[-10:]
            if sample:
                logger.info(
                    "  %4s %2s %4s  G  %7s  %6s  %4s %4s %5s │ split-plan",
                    "net", "N", "hub", "lat(ms)", "rew", "nb", "vb", "mp",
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
                        "  %4s %2s %3s%s  %d  %7.1f  %+6.2f  %4.2f %4.2f %5.2f │ %s%s",
                        ep["net_id"], ep["n_total"],
                        hub_s, hub_flag,
                        ep["groups"], ep["lat_ms"], ep["reward"],
                        ep["nb"], ep["vb"], ep.get("mp", 0.0),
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

        # ── Checkpoint ──
        if mean_rew > best_reward:
            best_reward = mean_rew
            torch.save(ac.state_dict(), best_path)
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
    torch.save(ac.state_dict(), final_path)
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
    parser.add_argument("--log-interval", type=int, default=LOG_INTERVAL,
                        help="Log every N rollouts (default: %(default)d). Use 1 for max detail.")
    parser.add_argument("--wandb-project", type=str, default="",
                        help="W&B project name. Leave empty to disable W&B logging.")
    parser.add_argument("--wandb-run-name", type=str, default="",
                        help="W&B run display name (optional).")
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
        log_interval=args.log_interval,
        wandb_project=args.wandb_project,
        wandb_run_name=args.wandb_run_name,
        entropy_coeff=args.entropy_coeff,
        clip_eps=args.clip_eps,
        best_model_path=args.best_model_path,
        final_model_path=args.final_model_path,
        resume_path=args.resume,
    )
