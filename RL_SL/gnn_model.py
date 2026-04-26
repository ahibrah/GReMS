"""
gnn_model.py – Graph Neural Network PPO Actor-Critic for variable-topology networks.

Architecture
------------
The flat 732-dim observation is parsed back into graph-structured inputs:

  Physical Network GNN (GraphSAGE):
    • Node features  : [compute_capacity, current_load, degree_norm,
                        path_flag, hub_score_norm]  →  5 dims/node
    • Edge weights   : bottleneck-bandwidth (Block 10) – weighted mean aggregation
    • 2 SAGE layers  → per-node embeddings (N, gnn_hidden)
                     + mean-pooled graph embedding (gnn_hidden,)

  DNN Model Encoder (MLP):
    • Inputs: per-group FLOPs/activation (Block 4) + per-layer split costs (Block 9)
    • → model embedding (model_hidden,)

  Shared context:
    • global_feats (40) + graph_emb (gnn_hidden) + model_emb (model_hidden)
    • → context vector (context_hidden,) via 2-layer MLP

  Action heads:
    • num_active_groups : MLP(context) → (num_groups_nvec,) logits
    • vertical weights  : MLP(context) → (max_groups, N_VERT_WEIGHTS) logits
    • horizontal chunks : MLP(context) → (max_groups, max_chunks) logits
    • hub selection     : point-wise scorer on node embeddings
                          → (MAX_NODES,) logits  (padded positions masked to –∞)
    • node assignment   : pointer-network cross-attention
                          role_queries (max_groups×max_chunks, gnn_hidden)
                          × node_embs^T → (max_groups×max_chunks, MAX_NODES) logits

  Critic:
    • MLP(context) → scalar V(s)

Key advantages over MLP:
  1. Hub/assignment heads operate directly on per-node embeddings → the policy
     "looks at" each node individually when choosing hub or worker roles.
  2. GNN aggregation is permutation-equivariant: reordering nodes does not change
     the quality of decisions, only the specific indices emitted.
  3. Padded nodes (beyond actual topology size) have zero features and no edges,
     so their embeddings stay near-zero and are masked to –∞ in hub/assignment
     logits, preventing the agent from accidentally selecting ghost nodes.
  4. Generalises to unseen topology sizes without re-training: the GNN processes
     variable numbers of real nodes while padding takes care of fixed tensor dims.
  5. Same flat obs interface as the MLP model — no changes to environment or
     training loop required.

Identical call interface to ActorCritic (model.py):
    action, log_prob, value = gnn_ac.act(obs)
    log_prob, entropy, value = gnn_ac.evaluate(obs, action)
"""

from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical

from action_space import ActionSpec, DEFAULT_SPEC
from config import MAX_NODES, MAX_GROUPS
from state_encoder import (
    NODE_STAT_DIM, LINK_STAT_DIM, TOPO_META_DIM, MODEL_DIM,
    TOPO_STRUCT_DIM, PER_NODE_DIM, ADJ_DIM, PATH_HUB_DIM,
    LAYER_SPLIT_COST_DIM, BOTTLENECK_BW_DIM, PREV_ACTION_DIM,
)


# ─────────────────────────────────────────────────────────────────────────────
# Observation block offsets (must stay in sync with state_encoder.py layout)
# ─────────────────────────────────────────────────────────────────────────────

_OFF_NODE_STATS  = 0 #offset of node_stats is at 0
_OFF_LINK_STATS  = _OFF_NODE_STATS   + NODE_STAT_DIM          # 16
_OFF_TOPO_META   = _OFF_LINK_STATS   + LINK_STAT_DIM          # 24
_OFF_MODEL_FEATS = _OFF_TOPO_META    + TOPO_META_DIM          # 29
_OFF_TOPO_STRUCT = _OFF_MODEL_FEATS  + MODEL_DIM              # 41
_OFF_PER_NODE    = _OFF_TOPO_STRUCT  + TOPO_STRUCT_DIM        # 56
_OFF_ADJ         = _OFF_PER_NODE     + PER_NODE_DIM           # 136
_OFF_PATH_HUB    = _OFF_ADJ          + ADJ_DIM                # 326
_OFF_SPLIT_COST  = _OFF_PATH_HUB     + PATH_HUB_DIM           # 366
_OFF_BOTTLENECK  = _OFF_SPLIT_COST   + LAYER_SPLIT_COST_DIM   # 408
_OFF_PREV_ACTION = _OFF_BOTTLENECK   + BOTTLENECK_BW_DIM      # 598
# Total: 598 + 134 = 732 ✓

# Dimension constants used in the model
_GLOBAL_DIM    = NODE_STAT_DIM + LINK_STAT_DIM + TOPO_META_DIM + TOPO_STRUCT_DIM  # 44
_NODE_FEAT_DIM = 6   # comp_norm, load, eff_cap, degree_norm, path_flag, hub_score
_MODEL_FLAT_DIM = MODEL_DIM + LAYER_SPLIT_COST_DIM  # 12 + 42 = 54

# Upper-triangle indices — computed once, moved to device on first use
_TRIU_ROWS, _TRIU_COLS = torch.triu_indices(MAX_NODES, MAX_NODES, offset=1)


# ─────────────────────────────────────────────────────────────────────────────
# Observation parser
# ─────────────────────────────────────────────────────────────────────────────

def _parse_obs(obs: torch.Tensor) -> dict:
    """
    Decompose flat obs tensor into graph-structured components.

    Parameters
    ----------
    obs : (B, obs_dim)  or  (obs_dim,)

    Returns a dict with keys:
      global_feats  : (B, 40)                aggregate stats (B1+B2+B3+B5)
      node_feats    : (B, MAX_NODES, 5)      per-node: [comp,load,deg,path,hub]
      adj           : (B, MAX_NODES, N)      binary adjacency matrix (symmetric)
      bw_adj        : (B, MAX_NODES, N)      bottleneck-BW matrix (symmetric)
      model_flat    : (B, 33)                model_feats + split_costs
      node_mask     : (B, MAX_NODES)         True = real node, False = padding
    """
    squeeze = obs.dim() == 1
    if squeeze:
        obs = obs.unsqueeze(0)
    B, dev = obs.shape[0], obs.device

    rows = _TRIU_ROWS.to(dev)
    cols = _TRIU_COLS.to(dev)

    # ── Global aggregate features (topology-size invariant) ──
    node_stats  = obs[:, _OFF_NODE_STATS  : _OFF_LINK_STATS]   # (B, 12)
    link_stats  = obs[:, _OFF_LINK_STATS  : _OFF_TOPO_META]    # (B, 8)
    topo_meta   = obs[:, _OFF_TOPO_META   : _OFF_MODEL_FEATS]  # (B, 5)
    topo_struct = obs[:, _OFF_TOPO_STRUCT : _OFF_PER_NODE]     # (B, 15)
    global_feats = torch.cat([node_stats, link_stats, topo_meta, topo_struct], dim=-1)

    # ── Per-node features (Blocks 6 + 8) ──
    per_node_flat = obs[:, _OFF_PER_NODE  : _OFF_ADJ]          # (B, 80)
    path_hub_flat = obs[:, _OFF_PATH_HUB  : _OFF_SPLIT_COST]   # (B, 40)
    per_node = per_node_flat.view(B, MAX_NODES, 4)             # (B, N, 4)
    path_hub = path_hub_flat.view(B, MAX_NODES, 2)             # (B, N, 2)
    node_feats = torch.cat([per_node, path_hub], dim=-1)       # (B, N, 6)

    # ── Adjacency matrices (reconstruct symmetric from upper triangle) ──
    adj_flat = obs[:, _OFF_ADJ        : _OFF_PATH_HUB  ]        # (B, 190)
    bw_flat  = obs[:, _OFF_BOTTLENECK : _OFF_PREV_ACTION]       # (B, 190)
    prev_act = obs[:, _OFF_PREV_ACTION:                ]        # (B, 134)

    adj    = torch.zeros(B, MAX_NODES, MAX_NODES, device=dev)
    bw_adj = torch.zeros(B, MAX_NODES, MAX_NODES, device=dev)
    adj[:, rows, cols]    = adj_flat
    adj[:, cols, rows]    = adj_flat
    bw_adj[:, rows, cols] = bw_flat
    bw_adj[:, cols, rows] = bw_flat

    # ── Model / split features ──
    model_feats_flat = obs[:, _OFF_MODEL_FEATS : _OFF_TOPO_STRUCT]  # (B, 12)
    split_costs      = obs[:, _OFF_SPLIT_COST  : _OFF_BOTTLENECK]   # (B, 42)
    model_flat = torch.cat([model_feats_flat, split_costs], dim=-1) # (B, 54)

    # ── Node mask: topo_meta[:, 0] = num_nodes / MAX_NODES ──
    # Identify which node slots are real vs. zero-padded.
    num_nodes_norm = topo_meta[:, 0]                                 # (B,)
    actual_nn = (num_nodes_norm * MAX_NODES).round().long().clamp(1, MAX_NODES)
    node_mask = torch.arange(MAX_NODES, device=dev).unsqueeze(0) < actual_nn.unsqueeze(1)

    return dict(
        global_feats=global_feats,
        node_feats=node_feats,
        adj=adj,
        bw_adj=bw_adj,
        model_flat=model_flat,
        node_mask=node_mask,
        prev_act=prev_act,
    )


# ─────────────────────────────────────────────────────────────────────────────
# GraphSAGE layer
# ─────────────────────────────────────────────────────────────────────────────

class SAGELayer(nn.Module):
    """
    GraphSAGE aggregation with bandwidth-weighted mean pooling.

        h_i' = LayerNorm( ReLU( W_self·h_i  +  W_neigh·mean_j( w_ij·h_j ) ) )

    w_ij is the bottleneck-bandwidth weight so nodes with high BW links
    contribute more to the aggregate signal.  Isolated / padded nodes
    (row-sum ≈ 0) receive zero neighbour signal and rely on their self-loop.

    Optional residual connection when in_dim == out_dim.
    """

    def __init__(self, in_dim: int, out_dim: int):
        super().__init__()
        self.lin_self  = nn.Linear(in_dim, out_dim)
        self.lin_neigh = nn.Linear(in_dim, out_dim, bias=False)
        self.norm      = nn.LayerNorm(out_dim)
        self.residual  = (in_dim == out_dim)

    def forward(self, h: torch.Tensor, edge_w: torch.Tensor) -> torch.Tensor:
        """
        h      : (B, N, in_dim)
        edge_w : (B, N, N)  – row = node, col = neighbour  (≥ 0, can be sparse)
        """
        deg    = edge_w.sum(-1, keepdim=True).clamp(min=1e-8)  # (B, N, 1)
        w_norm = edge_w / deg                                    # row-normalise
        agg    = torch.bmm(w_norm, h)                           # (B, N, in_dim)
        out    = F.relu(self.norm(self.lin_self(h) + self.lin_neigh(agg)))
        if self.residual:
            out = out + h
        return out


# ─────────────────────────────────────────────────────────────────────────────
# Physical Network GNN backbone
# ─────────────────────────────────────────────────────────────────────────────

class PhysicalNetworkGNN(nn.Module):
    """
    Multi-layer GraphSAGE encoder for the IoT physical network.

    Outputs
    -------
    node_emb  : (B, MAX_NODES, hidden_dim)   per-node embeddings
    graph_emb : (B, hidden_dim)              mean-pooled global embedding
    """

    def __init__(
        self,
        node_feat_dim: int = _NODE_FEAT_DIM,
        hidden_dim:    int = 128,
        num_layers:    int = 2,
    ):
        super().__init__()
        self.input_proj = nn.Sequential(
            nn.Linear(node_feat_dim, hidden_dim),
            nn.ReLU(),
        )
        self.layers = nn.ModuleList(
            [SAGELayer(hidden_dim, hidden_dim) for _ in range(num_layers)]
        )

    def forward(
        self,
        node_feats: torch.Tensor,
        bw_adj:     torch.Tensor,
        node_mask:  torch.Tensor = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        node_feats : (B, N, node_feat_dim)
        bw_adj     : (B, N, N)  BW-weighted adjacency (0 if no edge)
        node_mask  : (B, N) bool  True = real node, False = padding
                     If provided, graph_emb is averaged over real nodes only.
                     Without masking, padded near-zero embeddings dilute the
                     graph embedding (e.g. 50% dilution for a 10-node graph
                     padded to MAX_NODES=20).
        """
        h = self.input_proj(node_feats)   # (B, N, hidden)
        for layer in self.layers:
            h = layer(h, bw_adj)
        if node_mask is not None:
            mask_f    = node_mask.unsqueeze(-1).float()          # (B, N, 1)
            graph_emb = (h * mask_f).sum(dim=1) \
                        / mask_f.sum(dim=1).clamp(min=1.0)       # (B, hidden)
        else:
            graph_emb = h.mean(dim=1)
        return h, graph_emb


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def _mlp(sizes, act=nn.ReLU):
    """Build an MLP: Linear → act → … → Linear (no act on last layer)."""
    layers = []
    for i in range(len(sizes) - 1):
        layers.append(nn.Linear(sizes[i], sizes[i + 1]))
        if i < len(sizes) - 2:
            layers.append(act())
    return nn.Sequential(*layers)


# ─────────────────────────────────────────────────────────────────────────────
# GNN Actor-Critic
# ─────────────────────────────────────────────────────────────────────────────

class GNNActorCritic(nn.Module):
    """
    PPO Actor-Critic using a Graph Neural Network backbone.

    Drop-in replacement for ``ActorCritic`` (model.py):
        action, log_prob, value  = gnn_ac.act(obs)
        log_prob, entropy, value = gnn_ac.evaluate(obs, action)

    The flat obs vector is parsed into graph components internally.
    The ``obs_dim`` parameter is accepted for API compatibility but not used.

    Parameters
    ----------
    obs_dim        : int   – ignored; kept for API parity with ActorCritic
    spec           : ActionSpec
    gnn_hidden     : int   – per-node embedding dimension  (default 128)
    gnn_layers     : int   – number of GraphSAGE layers    (default 3)
    model_hidden   : int   – DNN model encoder output dim  (default 64)
    context_hidden : int   – shared context dimension      (default 256)
    """

    def __init__(
        self,
        obs_dim:        int,                          # API compat — not used
        spec:           ActionSpec = DEFAULT_SPEC,
        gnn_hidden:     int = 128,
        gnn_layers:     int = 3,
        model_hidden:   int = 64,
        context_hidden: int = 256,
    ):
        super().__init__()
        self.spec = spec
        mg  = spec.max_groups
        mc  = spec.max_chunks
        nn_ = spec.num_nodes   # MAX_NODES = 20
        nv  = spec.vertical_nvec
        ng  = spec.num_groups_nvec

        self._mg = mg
        self._mc = mc
        self._nn = nn_
        self._nv = nv
        self._ng = ng

        # ── Physical network encoder ──
        self.gnn = PhysicalNetworkGNN(
            node_feat_dim=_NODE_FEAT_DIM,
            hidden_dim=gnn_hidden,
            num_layers=gnn_layers,
        )

        # ── DNN model encoder ──
        self.model_enc = _mlp([_MODEL_FLAT_DIM, model_hidden, model_hidden], act=nn.ReLU)

        # ── Shared context ──
        # global (44) + gnn_emb (128) + model_emb (64) + prev_action (134) = 370
        ctx_in = _GLOBAL_DIM + gnn_hidden + model_hidden + PREV_ACTION_DIM
        self.context_mlp = _mlp([ctx_in, context_hidden, context_hidden], act=nn.ReLU)

        # ── Actor: global decision heads ──
        self.head_num_groups = nn.Linear(context_hidden, ng)
        self.head_vertical   = nn.Linear(context_hidden, mg * nv)
        self.head_horizontal = nn.Linear(context_hidden, mg * mc)

        # ── Actor: hub head (per-node point-wise scorer) ──
        self.hub_scorer = nn.Linear(gnn_hidden, 1)

        # ── Actor: assignment head (pointer network) ──
        # Learnable query per assignment slot; conditioned on global context.
        # score[role_r, node_i] = (role_emb[r] + ctx_proj) · node_emb[i]
        self.assignment_roles    = nn.Embedding(mg * mc, gnn_hidden)
        self.assignment_ctx_proj = nn.Linear(context_hidden, gnn_hidden, bias=False)

        # ── Critic ──
        self.critic_net = _mlp([context_hidden, context_hidden, 1], act=nn.ReLU)

        self._init_weights()

    def _init_weights(self):
        """Small orthogonal init for action heads."""
        for head in [
            self.head_num_groups, self.head_vertical,
            self.head_horizontal, self.hub_scorer,
        ]:
            nn.init.orthogonal_(head.weight, gain=0.01)
            if head.bias is not None:
                nn.init.zeros_(head.bias)
        nn.init.orthogonal_(self.assignment_ctx_proj.weight, gain=0.01)
        nn.init.orthogonal_(self.assignment_roles.weight, gain=0.01)

    # ──────────────────────────────────────────────
    # Core forward: returns 5-tuple logits + context
    # ──────────────────────────────────────────────

    def _forward(self, obs: torch.Tensor):
        """
        Full GNN forward pass.

        Parameters
        ----------
        obs : (B, obs_dim) – flat observation (batched or single-sample)

        Returns
        -------
        ng_logits  : (B, 1,     num_groups_nvec)
        v_logits   : (B, mg,    N_VERT_WEIGHTS)
        h_logits   : (B, mg,    max_chunks)
        hub_logits : (B, 1,     MAX_NODES)        – padded nodes masked to –∞
        a_logits   : (B, mg*mc, MAX_NODES)        – padded nodes masked to –∞
        context    : (B, context_hidden)
        """
        parsed = _parse_obs(obs)
        B      = parsed["global_feats"].shape[0]

        # ── GNN: per-node embeddings + graph embedding (masked over real nodes) ──
        node_emb, graph_emb = self.gnn(
            parsed["node_feats"], parsed["bw_adj"], parsed["node_mask"]
        )
        # node_emb: (B, MAX_NODES, gnn_hidden)
        # graph_emb: (B, gnn_hidden)

        # ── DNN model encoder ──
        model_emb = self.model_enc(parsed["model_flat"])   # (B, model_hidden)

        # ── Shared context ──
        ctx_in  = torch.cat(
            [parsed["global_feats"], graph_emb, model_emb, parsed["prev_act"]], dim=-1
        )
        context = self.context_mlp(ctx_in)                 # (B, context_hidden)

        # ── Global decision heads ──
        ng_logits = self.head_num_groups(context).reshape(B, 1, self._ng)   # (B, 1, ng)
        v_logits  = self.head_vertical(context).reshape(B, self._mg, self._nv)
        h_logits  = self.head_horizontal(context).reshape(B, self._mg, self._mc)

        # ── Hub head: per-node scorer ──
        hub_scores = self.hub_scorer(node_emb).squeeze(-1)  # (B, MAX_NODES)
        hub_logits = hub_scores.unsqueeze(1)                 # (B, 1, MAX_NODES)

        # ── Assignment head: pointer network ──
        # ctx_proj:  (B, gnn_hidden)
        # role_emb:  (mg*mc, gnn_hidden)  [broadcast over batch]
        ctx_proj   = self.assignment_ctx_proj(context)                        # (B, gnn_hidden)
        role_q     = self.assignment_roles.weight.unsqueeze(0) + ctx_proj.unsqueeze(1)
        # role_q: (B, mg*mc, gnn_hidden)
        a_logits   = torch.bmm(role_q, node_emb.transpose(-2, -1))
        # a_logits: (B, mg*mc, MAX_NODES)

        # ── Mask padded nodes to –∞ so they are never sampled ──
        node_mask = parsed["node_mask"]                     # (B, MAX_NODES) bool
        NEG_INF   = torch.finfo(hub_logits.dtype).min
        hub_logits = hub_logits.masked_fill(~node_mask.unsqueeze(1), NEG_INF)
        a_logits   = a_logits.masked_fill(~node_mask.unsqueeze(1), NEG_INF)

        return ng_logits, v_logits, h_logits, hub_logits, a_logits, context

    # ──────────────────────────────────────────────
    # Public interface (mirrors ActorCritic exactly)
    # ──────────────────────────────────────────────

    @torch.no_grad()
    def act(
        self, obs: torch.Tensor, deterministic: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Sample (or greedily pick) an action.

        Returns
        -------
        action   : int64 tensor
        log_prob : float tensor
        value    : float tensor
        """
        squeeze = obs.dim() == 1
        if squeeze:
            obs = obs.unsqueeze(0)

        ng_l, v_l, h_l, hub_l, a_l, context = self._forward(obs)

        if deterministic:
            ng_a  = ng_l.argmax(-1)    # (B, 1)
            v_a   = v_l.argmax(-1)     # (B, mg)
            h_a   = h_l.argmax(-1)     # (B, mg)
            hub_a = hub_l.argmax(-1)   # (B, 1)
            a_a   = a_l.argmax(-1)     # (B, mg*mc)
        else:
            ng_a  = Categorical(logits=ng_l).sample()
            v_a   = Categorical(logits=v_l).sample()
            h_a   = Categorical(logits=h_l).sample()
            hub_a = Categorical(logits=hub_l).sample()
            a_a   = Categorical(logits=a_l).sample()

        action = torch.cat([ng_a, v_a, h_a, hub_a, a_a], dim=-1)  # (B, total_dim)

        # Log-prob of the chosen action
        log_prob = (
            Categorical(logits=ng_l).log_prob(ng_a).sum(-1)
            + Categorical(logits=v_l).log_prob(v_a).sum(-1)
            + Categorical(logits=h_l).log_prob(h_a).sum(-1)
            + Categorical(logits=hub_l).log_prob(hub_a).sum(-1)
            + Categorical(logits=a_l).log_prob(a_a).sum(-1)
        )

        value = self.critic_net(context).squeeze(-1)   # (B,)

        if squeeze:
            return action.squeeze(0), log_prob.squeeze(0), value.squeeze(0)
        return action, log_prob, value

    def evaluate(
        self, obs: torch.Tensor, action: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Re-evaluate stored actions for PPO loss computation.

        Returns
        -------
        log_prob, entropy, value  – all of shape (batch,)
        """
        ng_l, v_l, h_l, hub_l, a_l, context = self._forward(obs)
        mg = self._mg

        # Unpack action vector (same layout as model.py)
        ng_a  = action[:, 0:1].long()
        v_a   = action[:, 1:1 + mg].long()
        h_a   = action[:, 1 + mg:1 + 2 * mg].long()
        hub_a = action[:, 1 + 2 * mg:2 + 2 * mg].long()
        a_a   = action[:, 2 + 2 * mg:].long()

        ng_d  = Categorical(logits=ng_l)
        v_d   = Categorical(logits=v_l)
        h_d   = Categorical(logits=h_l)
        hub_d = Categorical(logits=hub_l)
        a_d   = Categorical(logits=a_l)

        log_prob = (
            ng_d.log_prob(ng_a).sum(-1)
            + v_d.log_prob(v_a).sum(-1)
            + h_d.log_prob(h_a).sum(-1)
            + hub_d.log_prob(hub_a).sum(-1)
            + a_d.log_prob(a_a).sum(-1)
        )
        entropy = (
            ng_d.entropy().sum(-1)
            + v_d.entropy().sum(-1)
            + h_d.entropy().sum(-1)
            + hub_d.entropy().sum(-1)
            + a_d.entropy().sum(-1)
        )
        value = self.critic_net(context).squeeze(-1)
        return log_prob, entropy, value


# ─────────────────────────────────────────────────────────────────────────────
# Convenience factory
# ─────────────────────────────────────────────────────────────────────────────

def build_model(obs_dim: int, spec: ActionSpec) -> nn.Module:
    """
    Instantiate the GNN actor-critic.

    The MLP baseline (model.py) is kept for reference but is no longer
    used in training or evaluation.

    Parameters
    ----------
    obs_dim : flat observation dimension (accepted for API compatibility)
    spec    : ActionSpec

    Returns
    -------
    GNNActorCritic with act() and evaluate() methods.
    """
    return GNNActorCritic(obs_dim, spec)


# ─────────────────────────────────────────────────────────────────────────────
# Smoke test
# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import math
    from state_encoder import state_dim

    spec   = ActionSpec(num_nodes=MAX_NODES, max_chunks=MAX_NODES)
    obs_d  = state_dim()
    gnn_ac = GNNActorCritic(obs_d, spec)

    total_params = sum(p.numel() for p in gnn_ac.parameters() if p.requires_grad)
    print(f"GNNActorCritic | obs_dim={obs_d} | trainable params={total_params:,}")

    # Single-sample inference
    dummy = torch.randn(obs_d)
    action, lp, val = gnn_ac.act(dummy)
    print(f"act()  → action_dim={action.shape[-1]}  log_prob={lp.item():.3f}  "
          f"value={val.item():.3f}")

    # Batched evaluate (simulates PPO update)
    B = 16
    obs_b   = torch.randn(B, obs_d)
    act_b   = torch.stack([gnn_ac.act(obs_b[i])[0] for i in range(B)])
    lp_b, ent_b, val_b = gnn_ac.evaluate(obs_b, act_b)
    print(f"evaluate() → log_prob mean={lp_b.mean():.3f}  "
          f"entropy mean={ent_b.mean():.3f}  value mean={val_b.mean():.3f}")

    print(f"\nbuild_model() factory → {type(build_model(obs_d, spec)).__name__}")
