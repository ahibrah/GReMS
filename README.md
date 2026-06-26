# GReMS – Graph-Reinforced Neural Micro-Splitting over Dynamic Heterogeneous IoT Networks

GReMS is a PPO-based reinforcement learning agent that optimizes split-inference decisions for VGG-16 across distributed wireless IoT networks. The agent learns **where** to split the model (vertically, across pipeline stages) and **how** (horizontally, across parallel workers) to minimise end-to-end inference latency under dynamic compute load and link bandwidth conditions.

---

## Problem setting

- **Target model:** VGG-16 (21 layers: 13 Conv + 5 MaxPool + 3 FC). Input 224×224×3.
- **Network:** Variable-topology graphs (3–20 nodes). Nodes are IoT/edge devices with heterogeneous compute capacity (weight ∈ [1, 10] relative to Jetson Nano MAXN).
- **Channel dynamics:**
  - **Compute load** — two-state MMPP per node. LOW: ρ ≈ 0.10–0.35; HIGH: ρ ≈ 0.55–0.80. P(L→H) = 0.05, P(H→L) = 0.20 (steady-state P(HIGH) ≈ 20%).
  - **Link bandwidth** — Gilbert-Elliott per link. GOOD: 0.80–1.00 × base BW; BAD: 0.30–0.50 × base BW. P(G→B) = 0.10, P(B→G) = 0.40. Base BW drawn log-uniformly from 5–200 Mbit/s.
  - Both chains advance **once per episode** at `env.reset()`, so dynamics are stable within an episode (letting the critic estimate the full discounted return) but vary across episodes.
- **Baselines compared:** DiSNet, MoDNN, EnSplit.

---

## Agent architecture

The actor-critic (`GNNActorCritic` in [gnn_model.py](gnn_model.py)) uses:

- **GraphSAGE backbone** (3 layers, 128-dim hidden) — processes per-node features over the BW-weighted physical network graph. Outputs per-node embeddings and a mean-pooled graph embedding.
- **DNN model encoder** — MLP over per-layer split cost features (activation sizes, cumulative FLOPs).
- **Shared context MLP** (256-dim) — fuses global stats, graph embedding, model embedding, and the previous action.
- **Five action heads:**

| Head | Output | What it controls |
|------|--------|-----------------|
| `num_active_groups` | 1 categorical (1–6) | How many vertical pipeline stages |
| `vertical_weights` | 6 categoricals (8 bins each) | Layer-count weight per stage |
| `horizontal_chunks` | 6 categoricals (up to 20 bins) | Parallel workers per stage |
| `hub_selection` | per-node pointer | Which node aggregates and routes |
| `node_assignment` | pointer network (6×20 slots) | Which physical node fills each worker role |

Padded nodes (topology < MAX_NODES = 20) are masked to −∞ before sampling, so the agent never selects ghost nodes.

---

## Observation space

Fixed 542-dim vector (topology-size invariant through zero-padding and aggregate statistics):

| Block | Dims | Content |
|-------|------|---------|
| 1 – node stats | 16 | mean/std/min/max of compute, load, eff. capacity, degree |
| 2 – link stats | 8 | mean/std/min/max of bandwidth, latency |
| 3 – topo meta | 5 | num_nodes_norm, edge density, degree stats |
| 4 – model feats | 12 | cumulative FLOPs + max activation per group |
| 5 – topo struct | 15 | clustering, assortativity, path lengths, algebraic connectivity |
| 6 – per-node feats | 80 | [compute, load, eff_cap, degree] × 20 nodes, zero-padded |
| 7 – path/hub | 40 | [path_flag, hub_score_norm] × 20 nodes, zero-padded |
| 8 – layer split costs | 42 | [activation_size_norm, cumul_flops_frac] × 21 layers |
| 9 – bottleneck BW | 190 | pairwise min-path-BW upper triangle (20×20), zero-padded |
| 10 – prev action | 134 | normalised previous action vector |

---

## Reward

```
reward = -ALPHA * log(latency_ms)      # ALPHA = 5.0
```

Log-scale compresses the wide latency range (~100 ms to 100 000 ms) into a stable training signal. Shaped penalties are added for:
- **Connectivity:** penalty per disconnected hub-worker pair (curriculum-annealed 5→50 over 500k steps).
- **Single-node plan:** flat 140.0 penalty (keeps hub-only plans dominated).
- **Memory overload:** 200.0 penalty if any node holds more than `ceil(NUM_LAYERS / sqrt(N))` layers.
- **Routing quality bonus:** +5.0 when all inter-group links are in GOOD state.

---

## Training

```bash
python train_GReMS.py \
    --variable-networks ba \        # topology family: ba, ws, rgg, er, or mixed
    --run-id Final_G \
    --total-timesteps 6000000
```

Key hyperparameters (all in [config.py](config.py)):

| Parameter | Value |
|-----------|-------|
| Algorithm | PPO with GAE (γ=0.99, λ=0.95) |
| Learning rate | 3e-4, annealed linearly to 0 |
| Rollout steps | 512 |
| Batch size | 512 |
| PPO epochs | 4 |
| Clip ε | 0.2 |
| Entropy coefficient | 0.06 |
| Total timesteps | 6 000 000 |
| Network sizes (train) | 3–20 nodes |

Rewards are normalized online with Welford's running mean/variance before GAE so the critic target is always zero-mean unit-variance regardless of MMPP/G-E channel shifts.

Checkpoints are saved under `checkpoints/variable_networks_GReMS_<run-id>/`:
- `grems_best.pt` — best checkpoint by mean validation reward
- `grems_final.pt` — final checkpoint at end of training
- `grems_latest.pt` — latest checkpoint (for resuming)

The **final model** used for all evaluations is:
```
checkpoints/variable_networks_GReMS_Final_G_ft/grems_best.pt
```

---

## Evaluation

```bash
python evaluate_GReMS.py \
    --model checkpoints/variable_networks_GReMS_Final_G_ft/grems_best.pt \
    --topology-tag rgg \
    --num-sequences 10 \
    --num-steps 50 \
    --run-id Final_G
```

Runs `num_sequences` independent dynamic trajectories per test network. At every step, MMPP compute-load and G-E link-BW chains advance so all baselines (DiSNet, MoDNN, EnSplit) see the **same channel state** as GReMS. Results are aggregated by node size and saved to JSON.

Key flags:

| Flag | Default | Description |
|------|---------|-------------|
| `--topology-tag` | `rgg` | Topology family: `rgg`, `ba`, `ws`, `er` |
| `--num-sequences` | 10 | Independent trajectories per network |
| `--num-steps` | 50 | Steps per trajectory (both chains advance each step) |
| `--warmup-steps` | 0 | G-E/MMPP advances before GReMS starts recording |
| `--no-baselines` | off | Skip all baselines (faster RL-only evaluation) |
| `--save-json` | — | Save full results to JSON file |

## Variable network topologies

```bash
python generate_variable_networks.py
```

Generates topology files (NetworkX edge lists) saved under `variable_networks_<topo>/`. Four topology families supported: Barabási-Albert (`ba`), Watts-Strogatz (`ws`), Random Geometric Graph (`rgg`), Erdős-Rényi (`er`). Training sizes: N = 3–20 nodes; 50 train + 10 test networks per size.

---

## Baselines

All baselines are evaluated live (not cached) so they observe the same dynamic channel state as GReMS at each step:

| Baseline | File | Method |
|----------|------|--------|
| DiSNet | [run_disnet_live.py](run_disnet_live.py) | Vertical-group optimisation with horizontal spatial split |
| MoDNN | [run_modnn_live.py](run_modnn_live.py) | Hub broadcasts all 18 spatial layers to neighbours; FC layers on hub only |
| EnSplit | [run_ensplit_live.py](run_ensplit_live.py) | DDQN-based split; brute-force optimal when no checkpoint given |

---

## Project structure

```
GReMS/
├── train_GReMS.py              # PPO training loop
├── evaluate_GReMS.py           # Dynamic multi-sequence evaluator
├── environment.py              # Gymnasium split-inference environment
├── gnn_model.py                # GNN actor-critic (GraphSAGE + 5 action heads)
├── state_encoder.py            # 542-dim observation encoder
├── action_space.py             # Action spec and plan decoder
├── reward.py                   # -ALPHA * log(latency_ms)
├── network_dynamics.py         # MMPP (compute) + Gilbert-Elliott (BW) models
├── config.py                   # All hyperparameters and paths
├── profiling.py                # Layer profiling and graph-to-profile converter
├── generate_variable_networks.py  # BA / WS / RGG / ER topology generator
├── run_disnet_live.py          # DiSNet baseline (live latency)
├── run_modnn_live.py           # MoDNN baseline (live latency)
├── run_ensplit_live.py         # EnSplit baseline (live latency)
├── run_rl_live.py              # GReMS plan latency measurement
├── ensplit_ddqn.py             # EnSplit DDQN model definition
├── ensplit_env.py              # EnSplit training environment
├── train_ensplit.py            # EnSplit training script
├── utils.py                    # Logging, seeding, JSON helpers
├── checkpoints/
│   ├── variable_networks_GReMS_Final_G/
│   └── variable_networks_GReMS_Final_G_ft/
│       └── grems_best.pt       # Final trained model (used for evaluation)
├── variable_networks_rgg/      # RGG topology files (3–20 nodes)
├── variable_networks_ba*/      # BA topology files
├── variable_networks_ws/       # WS topology files
├── variable_networks_er/       # ER topology files
└── data/
    └── offline_profiles/       # Layer profiling data
```

---

## Requirements

Install from the project root:

```bash
pip install -r requirements.txt
```

Core dependencies: `torch`, `gymnasium`, `numpy`, `networkx`.

---

## Hardware

Training and evaluation were run on the **ETH student cluster** using an **NVIDIA GeForce RTX 5060 Ti** (CPU inference for latency measurements). Layer timing reference is calibrated to a Jetson Nano MAXN (7 253 ms for a full VGG-16 forward pass).
