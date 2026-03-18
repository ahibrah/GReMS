# RL_SL – Reinforcement Learning for Split Inference

This module contains a PPO-based RL agent that optimises split-inference decisions
for VGG-16 across distributed wireless networks.  The agent learns **where** and
**how** to split the model across network nodes in order to minimise end-to-end
inference latency.

---

## What was trained

- **Algorithm:** Proximal Policy Optimisation (PPO)
- **Model:** VGG-16 (13 Conv + 5 MaxPool + 3 FC layers)
- **Fixed-topology training:** Networks 0–3 (see [`../networks/`](../networks/))
- **Variable-topology training:** Randomly generated networks with 3–20 nodes
- **Checkpoints:**
  - `checkpoints/all_networks/ppo_best.pt` – best checkpoint for fixed networks
  - `checkpoints/variable_networks_v2/varnet-v4-20260316-1644_best.pt` – best checkpoint for variable topologies

---

## How to run evaluation

### Fixed-network evaluation

```bash
# from the RL_SL/ directory
python evaluate.py
```

Or via the shell script:

```bash
bash run_eval.sh
```

Optional flags:

| Flag | Default | Description |
|------|---------|-------------|
| `--episodes N` | as set in `config.py` | Number of evaluation episodes per network |
| `--verbose` | off | Print per-episode action breakdowns |
| `--deterministic` | on | Use mean action (off = sample from policy) |

### Variable-topology evaluation

```bash
bash run_variable_networks_v3.sh
```

---

## Training

```bash
bash run_train_disnet.sh       # fixed-topology training
bash run_variable_networks_v3.sh  # variable-topology training
```

To run a quick test training locally:

```bash
bash run_test_training.sh
```

---

## Generating variable network topologies

```bash
python generate_variable_networks.py
```

Topology files are saved to `variable_networks/` (3–20 nodes, 50 train + 10 test per size).

---

## Output plots

| Directory | Description |
|-----------|-------------|
| `plots/early_results/` | Initial fixed-network comparison plots (RL vs DiSNet vs MODNN) |
| `plots/disnet_networks/` | Updated fixed-network comparison plots |
| `plots/variable_networks/` | Variable-topology generalisation results |

---

## Project structure

```
RL_SL/
├── train.py                    # PPO training loop
├── evaluate.py                 # Evaluation script
├── environment.py              # Gym-style split-inference environment
├── model.py                    # ActorCritic network (PPO)
├── state_encoder.py            # Observation encoder
├── action_space.py             # Split-point action space definition
├── reward.py                   # Reward function (latency-based)
├── config.py                   # All hyperparameters and paths
├── profiling.py                # Hardware profiling utilities
├── run_disnet_live.py          # Live DiSNet execution
├── run_modnn_live.py           # Live MODNN execution
├── run_rl_live.py              # Live RL agent execution
├── generate_variable_networks.py  # Variable topology generator
├── run_eval.sh                 # Evaluation job script
├── run_train_disnet.sh         # Fixed-network training job script
├── run_variable_networks_v3.sh # Variable-topology training/eval job script
├── run_test_training.sh        # Quick local test training script
├── checkpoints/
│   ├── all_networks/
│   │   └── ppo_best.pt         # Best checkpoint for fixed networks
│   └── variable_networks_v2/
│       └── varnet-v4-20260316-1644_best.pt  # Best checkpoint for variable topologies
├── variable_networks/          # Generated topology files (3–20 nodes)
├── data/
│   ├── baselines.json          # Offline baseline measurements
│   └── offline_profiles/       # Layer profiling data
└── plots/
    ├── early_results/          # Early fixed-network results
    ├── disnet_networks/        # Updated fixed-network results
    └── variable_networks/      # Variable-topology results
```

---

## Requirements

Install dependencies from the project root:

```bash
pip install -r requirements.txt
```

---

## Hardware used

Training and evaluation were run on the **ETH student cluster** using an **NVIDIA GeForce RTX 5060 Ti**.
Results may differ slightly on different hardware due to live latency measurements.
