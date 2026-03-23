"""
model.py – MLP PPO Actor-Critic (REFERENCE ONLY — superseded by gnn_model.py).

NOTE: This file is kept for comparison purposes.
      Training and evaluation now use GNNActorCritic from gnn_model.py.
      Do not import ActorCritic from this file in new code.
----------------------------------------------------------------------
model.py – PPO Actor-Critic with discrete (MultiDiscrete) action heads.

Architecture
------------
Shared backbone  ──►  Actor head  ──►  5 sub-heads (Categorical logits):
                                        • num_active_groups  (1 × num_groups_nvec)
                                        • vertical split     (max_groups × N_VERT_WEIGHTS)
                                        • horizontal split   (max_groups × max_chunks)
                                        • hub selection      (1 × num_nodes)
                                        • node assignment    (max_groups × max_chunks × num_nodes)
                 ──►  Critic head ──►  scalar V(s)

Each sub-head outputs *logits* for an independent Categorical distribution.
Total log-prob = sum of per-decision log-probs; total entropy likewise.

Action vector layout (matches ActionSpec.multi_discrete_nvec):
  [0]          num_active_groups  ∈ {0 … num_groups_nvec-1}
  [1 … mg]     vertical weights   ∈ {0 … N_VERT_WEIGHTS-1}
  [mg+1 … 2mg] horizontal chunks  ∈ {0 … max_chunks-1}
  [2mg+1]      hub node           ∈ {0 … num_nodes-1}
  [2mg+2 …]    assignment         mg×mc values ∈ {0 … num_nodes-1}
"""

from typing import Tuple

import torch
import torch.nn as nn
from torch.distributions import Categorical

from action_space import ActionSpec, DEFAULT_SPEC
from state_encoder import state_dim


# ─────────────────────────────────────────────
# Helper: MLP builder
# ─────────────────────────────────────────────

def mlp(sizes, activation=nn.ReLU, output_activation=nn.Identity):
    """Build a multi-layer perceptron."""
    layers = []
    for i in range(len(sizes) - 1):
        layers.append(nn.Linear(sizes[i], sizes[i + 1]))
        act = activation if i < len(sizes) - 2 else output_activation
        layers.append(act())
    return nn.Sequential(*layers)


# ─────────────────────────────────────────────
# Discrete Actor (multi-head Categorical)
# ─────────────────────────────────────────────

class DiscreteActor(nn.Module):
    """
    Multi-head discrete actor.

    Each sub-action is modelled as an independent Categorical distribution.
    Sampling and evaluation are batched for efficiency using PyTorch's
    built-in broadcasting (Categorical over the last dim).
    """

    def __init__(
        self,
        obs_dim: int,
        spec: ActionSpec = DEFAULT_SPEC,
        hidden_sizes: Tuple[int, ...] = (256, 256),
    ):
        super().__init__()
        self.spec = spec
        mg = spec.max_groups
        mc = spec.max_chunks
        nn_ = spec.num_nodes
        nv = spec.vertical_nvec       # N_VERT_WEIGHTS
        ng = spec.num_groups_nvec     # max_groups - min_groups + 1

        # Shared feature extractor
        self.backbone = mlp([obs_dim] + list(hidden_sizes), activation=nn.ReLU)

        # Sub-heads (logits)
        self.head_num_groups = nn.Linear(hidden_sizes[-1], ng)
        self.head_vertical   = nn.Linear(hidden_sizes[-1], mg * nv)
        self.head_horizontal = nn.Linear(hidden_sizes[-1], mg * mc)
        self.head_hub        = nn.Linear(hidden_sizes[-1], nn_)
        self.head_assignment = nn.Linear(hidden_sizes[-1], mg * mc * nn_)

        # Cached dims for reshape
        self._mg = mg
        self._mc = mc
        self._nn = nn_
        self._nv = nv
        self._ng = ng

    def _logits(self, obs: torch.Tensor):
        """Compute logits for all five sub-heads."""
        if obs.dim() == 1:
            obs = obs.unsqueeze(0)
        feat = self.backbone(obs)

        ng_logits = self.head_num_groups(feat).reshape(-1, 1, self._ng)   # (B,1,ng)
        v  = self.head_vertical(feat).reshape(-1, self._mg, self._nv) # (B, 6, 8)
        h  = self.head_horizontal(feat).reshape(-1, self._mg, self._mc) # (B, 6, 20)
        hub = self.head_hub(feat).reshape(-1, 1, self._nn) # (B, 1, 20)
        a  = self.head_assignment(feat).reshape(-1, self._mg * self._mc, self._nn) # (B, 120, 20)
        return ng_logits, v, h, hub, a

    def sample(self, obs: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Sample discrete actions.

        Returns
        -------
        action : (batch, total_dim)  int64
        log_prob : (batch,)  float32
        """
        ng_logits, v_logits, h_logits, hub_logits, a_logits = self._logits(obs)

        ng_dist  = Categorical(logits=ng_logits)
        v_dist   = Categorical(logits=v_logits)
        h_dist   = Categorical(logits=h_logits)
        hub_dist = Categorical(logits=hub_logits)
        a_dist   = Categorical(logits=a_logits)

        ng_act  = ng_dist.sample()    # (batch, 1)
        v_act   = v_dist.sample()     # (batch, mg)
        h_act   = h_dist.sample()     # (batch, mg)
        hub_act = hub_dist.sample()   # (batch, 1)
        a_act   = a_dist.sample()     # (batch, mg*mc)

        action = torch.cat([ng_act, v_act, h_act, hub_act, a_act], dim=-1) #concat the 5 heads into action vector 

        log_prob = (
            ng_dist.log_prob(ng_act).sum(-1)
            + v_dist.log_prob(v_act).sum(-1) #sum log-probs across the mg (max_groups=6) dimension for vertical split
            + h_dist.log_prob(h_act).sum(-1)
            + hub_dist.log_prob(hub_act).sum(-1)
            + a_dist.log_prob(a_act).sum(-1)
        )#log probability of the sampled action is the sum of log probabilities of each sub-action (since they are independent)
        return action, log_prob

    def greedy(self, obs: torch.Tensor) -> torch.Tensor:
        """Deterministic (argmax) action."""
        ng_logits, v_logits, h_logits, hub_logits, a_logits = self._logits(obs)
        return torch.cat([
            ng_logits.argmax(-1),
            v_logits.argmax(-1),
            h_logits.argmax(-1),
            hub_logits.argmax(-1),
            a_logits.argmax(-1),
        ], dim=-1) #returns for every head the value with highest probability (greedy action)

    def evaluate_actions(
        self, obs: torch.Tensor, actions: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Re-evaluate log-prob and entropy for stored actions.

        Parameters
        ----------
        obs : (batch, obs_dim)
        actions : (batch, total_dim)  int or float (will be cast to long)

        Returns
        -------
        log_prob : (batch,)
        entropy  : (batch,)
        """
        ng_logits, v_logits, h_logits, hub_logits, a_logits = self._logits(obs)
        mg = self._mg

        # Layout: [num_groups(1), vert(mg), horiz(mg), hub(1), assign(mg*mc)] - splitting action vector into sub-actions for log-prob calculation
        ng_act  = actions[:, 0:1].long()
        v_act   = actions[:, 1:1 + mg].long()
        h_act   = actions[:, 1 + mg:1 + 2 * mg].long()
        hub_act = actions[:, 1 + 2 * mg:2 + 2 * mg].long()
        a_act   = actions[:, 2 + 2 * mg:].long()

        #compute logits for each sub-action and create Categorical distributions to compute log-prob and entropy
        ng_dist  = Categorical(logits=ng_logits)
        v_dist   = Categorical(logits=v_logits)
        h_dist   = Categorical(logits=h_logits)
        hub_dist = Categorical(logits=hub_logits)
        a_dist   = Categorical(logits=a_logits)

        #log-prob of the action is the sum of log-probs of each sub-action (since they are independent)
        log_prob = (
            ng_dist.log_prob(ng_act).sum(-1)
            + v_dist.log_prob(v_act).sum(-1)
            + h_dist.log_prob(h_act).sum(-1)
            + hub_dist.log_prob(hub_act).sum(-1)
            + a_dist.log_prob(a_act).sum(-1)
        )
        #entropy of the action is the sum of entropies of each sub-action (since they are independent). Entropy tells us how uncertain the policy is about its action choice (higher entropy = more exploration, lower entropy = more exploitation)
        entropy = (
            ng_dist.entropy().sum(-1)
            + v_dist.entropy().sum(-1)
            + h_dist.entropy().sum(-1)
            + hub_dist.entropy().sum(-1)
            + a_dist.entropy().sum(-1)
        )
        return log_prob, entropy


# ─────────────────────────────────────────────
# Critic (value function)
# ─────────────────────────────────────────────

class Critic(nn.Module):
    """Simple MLP value network  V(s) → scalar."""

    def __init__(
        self,
        obs_dim: int,
        hidden_sizes: Tuple[int, ...] = (256, 256),
    ):
        super().__init__()
        self.net = mlp(list([obs_dim] + list(hidden_sizes)) + [1])

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.net(obs).squeeze(-1)


# ─────────────────────────────────────────────
# Combined Actor-Critic
# ─────────────────────────────────────────────

class ActorCritic(nn.Module):
    """
    PPO Actor-Critic with a multi-head discrete actor.

    Usage::

        ac = ActorCritic(obs_dim, spec)
        obs_t = torch.as_tensor(obs, dtype=torch.float32)

        # Sample action
        action, log_prob, value = ac.act(obs_t)

        # Evaluate (for PPO update)
        log_prob, entropy, value = ac.evaluate(obs_batch, action_batch)
    """

    def __init__(
        self,
        obs_dim: int,
        spec: ActionSpec = DEFAULT_SPEC,
        hidden_sizes: Tuple[int, ...] = (256, 256),
    ):
        super().__init__()
        self.actor = DiscreteActor(obs_dim, spec, hidden_sizes)
        self.critic = Critic(obs_dim, hidden_sizes)

    # ── Inference helpers ──

    @torch.no_grad()
    def act(
        self, obs: torch.Tensor, deterministic: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Sample (or greedily pick) an action.

        Returns
        -------
        action : int64 tensor
        log_prob : float tensor
        value : float tensor
        """
        if obs.dim() == 1:
            obs = obs.unsqueeze(0)

        if deterministic:
            action = self.actor.greedy(obs)
            log_prob, _ = self.actor.evaluate_actions(obs, action)
        else:
            action, log_prob = self.actor.sample(obs)

        value = self.critic(obs)

        return action.squeeze(0), log_prob.squeeze(0), value.squeeze(0)

    def evaluate(
        self, obs: torch.Tensor, action: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Re-evaluate actions for PPO loss computation.

        Returns
        -------
        log_prob, entropy, value   – all of shape (batch,)
        """
        log_prob, entropy = self.actor.evaluate_actions(obs, action)
        value = self.critic(obs)
        return log_prob, entropy, value


# ──────────────────────────────────────────────────
# Quick smoke test
# ──────────────────────────────────────────────────
if __name__ == "__main__":
    spec = ActionSpec(num_nodes=10, max_chunks=10)
    obs_d = state_dim()   # 52-dim, topology-agnostic
    ac = ActorCritic(obs_d, spec)
    dummy_obs = torch.randn(obs_d)
    action, lp, val = ac.act(dummy_obs)
    print(f"obs_dim={obs_d}  action_dim={action.shape[-1]}  "
          f"log_prob={lp.item():.3f}  value={val.item():.3f}")
    print(f"action dtype={action.dtype}  sample values={action[:14].tolist()}")
    print(f"  slot[0] = num_active_groups raw = {action[0].item()}  "
          f"→ active groups = {action[0].item() + spec.min_groups}")
