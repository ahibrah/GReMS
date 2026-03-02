"""
train.py – PPO training loop for the split-inference optimizer.

Workflow
-------
1. Collect a batch of rollouts from ``SplitEnv`` (contextual-bandit style).
2. Compute advantages (trivial for one-step: advantage = reward − V(s)).
3. Run multiple PPO update epochs on the batch.
4. Repeat until ``TOTAL_TIMESTEPS`` is reached.
5. Save the best checkpoint.

Run::

    python train.py                 # with default config
    python train.py --timesteps 100000 --lr 1e-4
"""

import argparse
import time
from collections import deque
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from config import (
    BEST_MODEL_PATH,
    CHECKPOINT_DIR,
    DEVICE,
    DISNET_BW_CAP,
    DISNET_GRAPH_PATH,
    DISNET_GRAPH_PATHS,
    NUM_ROLLOUT_STEPS,
    PPO_BATCH_SIZE,
    PPO_CLIP_EPS,
    PPO_ENTROPY_COEFF,
    PPO_EPOCHS,
    PPO_GAE_LAMBDA,
    PPO_GAMMA,
    PPO_LR,
    PPO_MAX_GRAD_NORM,
    PPO_VALUE_COEFF,
    SEED,
    TOTAL_TIMESTEPS,
    LOG_INTERVAL,
)
from action_space import DEFAULT_SPEC
from environment import SplitEnv
from model import ActorCritic
from state_encoder import state_dim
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
    ac: ActorCritic,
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
    """
    Run PPO clipped-objective updates.

    Returns
    -------
    dict with mean losses over all epochs.
    """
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
    disnet_network: bool = False,
    all_networks: bool = False,
) -> ActorCritic:
    """
    Train the PPO agent and save the best model.

    Parameters
    ----------
    total_timesteps : int
    rollout_steps : int
    lr : float
    seed : int
    device : str
    use_offline_profiles : bool
    disnet_network : bool
        If True, load DiSNet's network0 graph and train on that topology.
    all_networks : bool
        If True, train on ALL 4 DiSNet networks (cycling each rollout).
        This produces one model that generalises across topologies.

    Returns
    -------
    ActorCritic  – trained model.
    """
    set_seed(seed)

    # ── Build environment(s) ──
    if all_networks:
        # Multi-network mode: create one env per DiSNet network
        from profiling import generate_profiles_from_disnet_graph
        envs = []
        for net_idx, net_path in enumerate(DISNET_GRAPH_PATHS):
            if not net_path.exists():
                logger.warning("Network %s not found, skipping.", net_path)
                continue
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
                network_id=net_idx,
            )
            envs.append(env)
        assert len(envs) > 0, "No DiSNet networks found!"
        logger.info("Multi-network training: %d networks", len(envs))

        # All networks have same num_nodes (10), use first for model init
        ref_env = envs[0]
        ckpt_dir = CHECKPOINT_DIR / "all_networks"
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        best_path = ckpt_dir / "ppo_best.pt"
        final_path = ckpt_dir / "ppo_final.pt"

    elif disnet_network:
        from profiling import generate_profiles_from_disnet_graph
        node_profiles, link_profiles = generate_profiles_from_disnet_graph(
            str(DISNET_GRAPH_PATH),
            max_bandwidth_cap=DISNET_BW_CAP,
        )
        num_nodes = len(node_profiles)
        logger.info("DiSNet network mode: %d nodes from %s", num_nodes, DISNET_GRAPH_PATH)
        ref_env = SplitEnv(
            num_nodes=num_nodes,
            max_chunks=num_nodes,
            use_offline_profiles=use_offline_profiles,
            seed=seed,
            inject_node_profiles=node_profiles,
            inject_link_profiles=link_profiles,
        )
        envs = [ref_env]
        ckpt_dir = CHECKPOINT_DIR / "disnet_network"
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        best_path = ckpt_dir / "ppo_best.pt"
        final_path = ckpt_dir / "ppo_final.pt"
    else:
        ref_env = SplitEnv(use_offline_profiles=use_offline_profiles, seed=seed)
        envs = [ref_env]
        best_path = BEST_MODEL_PATH
        final_path = CHECKPOINT_DIR / "ppo_final.pt"

    # ── Model ──
    obs_d = state_dim(ref_env.num_nodes, ref_env.max_groups)
    ac = ActorCritic(obs_d, ref_env.spec_action).to(device)
    optimizer = optim.Adam(ac.parameters(), lr=lr)

    buffer = RolloutBuffer()
    best_reward = -float("inf")
    reward_history = deque(maxlen=100)
    latency_history = deque(maxlen=100)
    penalty_history = deque(maxlen=100)
    node_pen_history = deque(maxlen=100)
    div_pen_history = deque(maxlen=100)
    hub_history: deque = deque(maxlen=100)
    distinct_history = deque(maxlen=100)

    global_step = 0
    rollout_count = 0
    n_envs = len(envs)

    logger.info("Starting PPO training  |  timesteps=%d  rollout=%d  lr=%.1e  envs=%d",
                total_timesteps, rollout_steps, lr, n_envs)

    while global_step < total_timesteps:
        # ── Linear LR annealing ──
        frac = 1.0 - global_step / total_timesteps
        cur_lr = lr * frac
        for pg in optimizer.param_groups:
            pg["lr"] = cur_lr

        # ── Collect rollout (mix all environments within each rollout) ──
        buffer.clear()
        for _ in range(rollout_steps):
            env_idx = np.random.randint(n_envs)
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
            penalty_history.append(info.get("conn_penalty", 0.0))
            node_pen_history.append(info.get("node_penalty", 0.0))
            div_pen_history.append(info.get("diversity_penalty", 0.0))
            hub_history.append(info.get("hub_node", -1))
            distinct_history.append(info.get("num_distinct_nodes", 0))
            global_step += 1

        # ── PPO update ──
        obs_b, act_b, logp_b, adv_b, ret_b = buffer.get(device)
        losses = ppo_update(ac, optimizer, obs_b, act_b, logp_b, adv_b, ret_b)

        rollout_count += 1

        # ── Logging ──
        mean_rew = np.mean(reward_history)
        mean_lat = np.mean(latency_history)
        mean_pen = np.mean(penalty_history)
        mean_node_pen = np.mean(node_pen_history)
        mean_div_pen = np.mean(div_pen_history)
        mean_dist = np.mean(distinct_history)
        # Most-common hub in recent window (mode)
        hub_mode = int(max(set(hub_history), key=lambda h: list(hub_history).count(h))) if hub_history else -1

        if rollout_count % LOG_INTERVAL == 0 or global_step >= total_timesteps:
            logger.info(
                "step=%d  rollout=%d  envs=%d(mixed)  mean_reward=%.4f  mean_latency=%.2f ms  "
                "conn_pen=%.2f  node_pen=%.2f  div_pen=%.2f  nodes=%.1f  hub=%d  "
                "pg_loss=%.4f  v_loss=%.4f  entropy=%.4f",
                global_step, rollout_count, n_envs, mean_rew, mean_lat,
                mean_pen, mean_node_pen, mean_div_pen, mean_dist, hub_mode,
                losses["policy_loss"], losses["value_loss"], losses["entropy"],
            )

        # ── Checkpoint ──
        if mean_rew > best_reward:
            best_reward = mean_rew
            torch.save(ac.state_dict(), best_path)
            logger.info("  ✓ New best model saved (reward=%.4f)", best_reward)

    # Final save
    torch.save(ac.state_dict(), final_path)
    logger.info("Training complete.  Final model → %s", final_path)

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
    parser.add_argument("--disnet-network", action="store_true",
                        help="Train on DiSNet's network0 topology only")
    parser.add_argument("--all-networks", action="store_true",
                        help="Train on ALL 4 DiSNet networks (cycling each rollout)")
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
        disnet_network=args.disnet_network,
        all_networks=args.all_networks,
    )
