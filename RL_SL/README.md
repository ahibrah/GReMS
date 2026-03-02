# RL_SL – Reinforcement Learning for Split Inference (Early Results)

This module contains a PPO-based RL agent that optimises split-inference decisions
for VGG-16 across distributed wireless networks.  The agent learns **where** and
**how** to split the model across network nodes in order to minimise end-to-end
inference latency.

---

## What was trained

- **Algorithm:** Proximal Policy Optimisation (PPO)
- **Model:** VGG-16 (13 Conv + 5 MaxPool + 3 FC layers)
- **Training networks:** Networks 0–3 (see [`../networks/`](../networks/))
- **Checkpoints:** `checkpoints/all_networks/ppo_best.pt` (best) and `ppo_final.pt` (final epoch)

---

## How to view the early results

Simply run `evaluate.py`.  It automatically:

1. Loads the trained PPO checkpoint from `checkpoints/all_networks/ppo_best.pt`
2. Runs **DiSNet Live** and **MODNN Live** on the hardware (used: NVIDIA GeForce RTX 5060 Ti on the cluster)
3. Compares all three approaches and saves comparison plots to `plots/`

```bash
# from the RL_SL/ directory
python evaluate.py
```

Optional flags:

| Flag | Default | Description |
|------|---------|-------------|
| `--episodes N` | as set in `config.py` | Number of evaluation episodes per network |
| `--verbose` | off | Print per-episode action breakdowns |
| `--deterministic` | on | Use mean action (off = sample from policy) |

---

## Output plots

After running `evaluate.py` the following plots are saved in `plots/`:

| Plot | Description |
|------|-------------|
| **A1** – Line plot | RL Agent vs DiSNet-Live latency across networks |
| **A1b** – Bar chart | Same comparison as A1 in bar form |
| **A2** – Bar chart | Improvement (%) of RL Agent over DiSNet-Live |
| **B1** – Bar chart | RL Agent vs DiSNet-Live vs MODNN-Live latency |
| **B1b** – Line plot | Same full comparison in line form |
| **B2** – Bar chart | Speedup factor of RL Agent over both baselines |

---

## Project structure

```
RL_SL/
├── train.py              # PPO training loop
├── evaluate.py           # ← run this to reproduce results
├── environment.py        # Gym-style split-inference environment
├── model.py              # ActorCritic network (PPO)
├── state_encoder.py      # Observation encoder
├── action_space.py       # Split-point action space definition
├── reward.py             # Reward function (latency-based)
├── config.py             # All hyperparameters and paths
├── baseline_disnet.py    # DiSNet-Live baseline runner
├── run_disnet_live.py    # Live DiSNet execution
├── run_modnn_live.py     # Live MODNN execution
├── profiling.py          # Hardware profiling utilities
├── checkpoints/
│   └── all_networks/
│       ├── ppo_best.pt   # Best checkpoint (used for evaluation)
│       └── ppo_final.pt  # Final training checkpoint
├── data/
│   ├── baselines.json         # Offline baseline measurements
│   └── offline_profiles/      # Layer / node / link profiling data
└── plots/                # Generated comparison plots (after running evaluate.py)
```

---

## Requirements

Install dependencies from the project root:

```bash
pip install -r requirements.txt
```

---

## Hardware used

Evaluation was run on the **ETH student cluster** using an **NVIDIA GeForce RTX 5060 Ti**.
Results may differ slightly on different hardware due to live latency measurements.
