"""
config.py – Central configuration for the RL-based split-inference optimizer.

Contains:
  • RL / PPO hyper-parameters
  • Environment sizing (max groups, chunks, nodes)
  • File paths for offline profiling data
  • Neural-network model description imported from DiSNet configurations
"""

import os
from pathlib import Path

# ──────────────────────────────────────────────
# Project paths
# ──────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent
DATA_DIR = PROJECT_ROOT / "data"
PROFILE_DIR = DATA_DIR / "offline_profiles"

# Ensure directories exist
PROFILE_DIR.mkdir(parents=True, exist_ok=True)

# Profiling file paths (JSON) — only used by profiling.py CLI to save
# custom timed runs; not required for training or evaluation.
LAYER_PROFILE_PATH = PROFILE_DIR / "layer_profiles.json"

# Trained model checkpoint
CHECKPOINT_DIR = PROJECT_ROOT / "checkpoints"
CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
BEST_MODEL_PATH = CHECKPOINT_DIR / "ppo_best.pt"

# Variable-topology networks checkpoint (separate from DiSNet checkpoint)
VARIABLE_NET_CHECKPOINT_DIR = CHECKPOINT_DIR / "variable_networks_gnn"
VARIABLE_NET_CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
VARIABLE_NET_BEST_PATH = VARIABLE_NET_CHECKPOINT_DIR / "ppo_best.pt"
VARIABLE_NET_FINAL_PATH = VARIABLE_NET_CHECKPOINT_DIR / "ppo_final.pt"

# ──────────────────────────────────────────────
# Neural network (target model being split)
# ──────────────────────────────────────────────
# Full VGG-16 architecture as used by DiSNet (models/model_vgg16.py).
# 21 layers: 13 Conv + 5 MaxPool + 3 FC.  Input: 224×224×3.
# Each tuple: (type, in_ch, out_ch, kernel/size, activation_size, flops)
# FLOPs convention: out_ch × H_out × W_out × k × k × in_ch  (multiplications only)
MODEL_CFG = [
    # ── Block 1 (224×224) ──
    ("C",   3,   64, 3,  64 * 224 * 224,   64 * 224 * 224 * 3 * 3 * 3),    #  0
    ("C",  64,   64, 3,  64 * 224 * 224,   64 * 224 * 224 * 3 * 3 * 64),   #  1
    ("M",  64,   64, 2,  64 * 112 * 112,   0),                              #  2
    # ── Block 2 (112×112) ──
    ("C",  64,  128, 3, 128 * 112 * 112,  128 * 112 * 112 * 3 * 3 * 64),   #  3
    ("C", 128,  128, 3, 128 * 112 * 112,  128 * 112 * 112 * 3 * 3 * 128),  #  4
    ("M", 128,  128, 2, 128 *  56 *  56,   0),                              #  5
    # ── Block 3 (56×56) ──
    ("C", 128,  256, 3, 256 *  56 *  56,  256 *  56 *  56 * 3 * 3 * 128),  #  6
    ("C", 256,  256, 3, 256 *  56 *  56,  256 *  56 *  56 * 3 * 3 * 256),  #  7
    ("C", 256,  256, 3, 256 *  56 *  56,  256 *  56 *  56 * 3 * 3 * 256),  #  8
    ("M", 256,  256, 2, 256 *  28 *  28,   0),                              #  9
    # ── Block 4 (28×28) ──
    ("C", 256,  512, 3, 512 *  28 *  28,  512 *  28 *  28 * 3 * 3 * 256),  # 10
    ("C", 512,  512, 3, 512 *  28 *  28,  512 *  28 *  28 * 3 * 3 * 512),  # 11
    ("C", 512,  512, 3, 512 *  28 *  28,  512 *  28 *  28 * 3 * 3 * 512),  # 12
    ("M", 512,  512, 2, 512 *  14 *  14,   0),                              # 13
    # ── Block 5 (14×14) ──
    ("C", 512,  512, 3, 512 *  14 *  14,  512 *  14 *  14 * 3 * 3 * 512),  # 14
    ("C", 512,  512, 3, 512 *  14 *  14,  512 *  14 *  14 * 3 * 3 * 512),  # 15
    ("C", 512,  512, 3, 512 *  14 *  14,  512 *  14 *  14 * 3 * 3 * 512),  # 16
    ("M", 512,  512, 2, 512 *   7 *   7,   0),                              # 17
    # ── Fully connected ──
    ("D", 7 * 7 * 512, 4096, 1, 4096,  7 * 7 * 512 * 4096),               # 18
    ("D", 4096,        4096, 1, 4096,  4096 * 4096),                        # 19
    ("D", 4096,        1000, 1, 1000,  4096 * 1000),                        # 20
]
NUM_LAYERS = len(MODEL_CFG)  # 21

# ──────────────────────────────────────────────
# Per-layer CPU forward times (ms)
# ──────────────────────────────────────────────
# Measured on the server CPU via  python profiling.py --device cpu
# and stored here so that no separate profiling step is needed before
# training or evaluation.  These serve as IoT-device compute proxies
# (CPU is roughly comparable to a Jetson Nano / Raspberry Pi 4 for
# VGG-16 inference).  Total ≈ 896 ms for a full forward pass.
LAYER_FWD_MS = [
    102.388,  #  0  conv1_1
    193.368,  #  1  conv1_2
      1.880,  #  2  pool1
      3.295,  #  3  conv2_1
     97.095,  #  4  conv2_2
      0.945,  #  5  pool2
      3.367,  #  6  conv3_1
     94.969,  #  7  conv3_2
     96.094,  #  8  conv3_3
      0.495,  #  9  pool3
      2.991,  # 10  conv4_1
     96.467,  # 11  conv4_2
     96.289,  # 12  conv4_3
      0.256,  # 13  pool4
      1.980,  # 14  conv5_1
      2.011,  # 15  conv5_2
      2.110,  # 16  conv5_3
      0.076,  # 17  pool5
    100.073,  # 18  fc6
      0.280,  # 19  fc7
      0.106,  # 20  fc8
]

# ──────────────────────────────────────────────
# VGG-16 spatial & kernel config (for FoV computation)
# ──────────────────────────────────────────────
# (kernel_size, stride, padding) per layer – matches vgg16 dict in field_DiSNet.py
LAYER_KERNEL_CFG = [
    (3, 1, 1),  #  0  conv1_1
    (3, 1, 1),  #  1  conv1_2
    (2, 2, 0),  #  2  pool1
    (3, 1, 1),  #  3  conv2_1
    (3, 1, 1),  #  4  conv2_2
    (2, 2, 0),  #  5  pool2
    (3, 1, 1),  #  6  conv3_1
    (3, 1, 1),  #  7  conv3_2
    (3, 1, 1),  #  8  conv3_3
    (2, 2, 0),  #  9  pool3
    (3, 1, 1),  # 10  conv4_1
    (3, 1, 1),  # 11  conv4_2
    (3, 1, 1),  # 12  conv4_3
    (2, 2, 0),  # 13  pool4
    (3, 1, 1),  # 14  conv5_1
    (3, 1, 1),  # 15  conv5_2
    (3, 1, 1),  # 16  conv5_3
    (2, 2, 0),  # 17  pool5
    (0, 0, 0),  # 18  fc6
    (0, 0, 0),  # 19  fc7
    (0, 0, 0),  # 20  fc8
]

# Output spatial height of each layer (Conv3+pad1 preserves, Pool/2 halves)
LAYER_SPATIAL_OUT = [
    224, 224, 112,          # layers  0– 2
    112, 112,  56,          # layers  3– 5
     56,  56,  56, 28,      # layers  6– 9
     28,  28,  28, 14,      # layers 10–13
     14,  14,  14,  7,      # layers 14–17
      0,   0,   0,          # layers 18–20 (FC — no spatial dim)
]

# ──────────────────────────────────────────────
# IoT Reference LUT  (Jetson Nano MAXN, calibrated)
# ──────────────────────────────────────────────
# DiSNet measured Jetson Nano MAXN (CPU, float32, VGG-16): 7 253.3 ms total.
# Server CPU total from LAYER_FWD_MS above:                   896.5 ms.
# Calibration scale: 7253.3 / 896.5 ≈ 8.09×
#
# IOT_REF_WEIGHT = 1  ↔  Jetson Nano MAXN speed (slowest reference device).
# A node of weight W executes layer l in:
#     LAYER_IOT_FWD_MS[l] * IOT_REF_WEIGHT / W   milliseconds
# which gives:
#   weight=1  → Jetson Nano MAXN speed  (~7 250 ms total)
#   weight=4  → 5W-mode Nano equivalent (~4 200 ms / 8.09 × 4 ≈ 4 × ratio)
#   weight=10 → fast edge node           (~  725 ms total)
#
# This keeps results directly comparable with DiSNet paper measurements
# while correctly modelling heterogeneous node capacities via node_weight.
_IOT_CALIBRATION_SCALE = 7253.297 / 896.5   # ≈ 8.09
IOT_REF_WEIGHT         = 1                   # reference node weight (Jetson Nano MAXN)
LAYER_IOT_FWD_MS       = [t * _IOT_CALIBRATION_SCALE for t in LAYER_FWD_MS]

# ──────────────────────────────────────────────
# IoT network
# ──────────────────────────────────────────────
NUM_NODES = 10                      # number of IoT / edge nodes (matches DiSNet networks)
DEFAULT_COMP_POWERS = [4, 2, 4, 8, 4, 2, 8, 7, 6, 9]   # from DiSNet network0 node caps
DEFAULT_TRANS_POWERS = [1.0, 1.0, 1.0, 1.0, 1.0,
                        1.0, 1.0, 1.0, 1.0, 1.0]        # normalised (bandwidth from graph)

# ── Variable-topology generalisation ──
# MAX_NODES is the largest topology we ever train/evaluate on.
# All observations are padded to state_dim(MAX_NODES, MAX_GROUPS) so a
# SINGLE model works across ALL network sizes (3 … MAX_NODES nodes).
MAX_NODES = 20                      # pad observations & action-space to this size
VARIABLE_NETWORKS_DIR = PROJECT_ROOT / "variable_networks"
# Training sizes (held-out test: 20 nodes)
VARIABLE_TRAIN_SIZES = [3, 4, 5, 6, 7, 8, 9, 10]
VARIABLE_TEST_SIZES  = [20]

# ── DiSNet network comparison mode ──
# Paths to all 4 DiSNet NetworkX graphs for direct comparison.
DISNET_NETWORKS_DIR = PROJECT_ROOT.parent / "networks"
DISNET_GRAPH_PATHS = [
    DISNET_NETWORKS_DIR / f"network{i}.txt" for i in range(4)
]
DISNET_GRAPH_PATH = DISNET_GRAPH_PATHS[0]   # default (backward compat)
# DISNET_BW_CAP: ceiling applied when loading any network topology.
# Must be ≥ BW_RANGE upper bound in generate_variable_networks.py.
# At ~1 300 Mbit/s horizontal splitting starts to beat hub-only for
# VGG16 in a star topology; 10 000 Mbit/s is the upper training cap.
DISNET_BW_CAP = 200.0      # Mbit/s – matches BW_RANGE upper bound

# DISNET_PAPER_BW_CAP: bandwidth cap used in the original DiSNet paper
# experiments (get_throughput_cap() → [10, 15] Mbit/s).  Use this for
# run_all_networks() comparisons against CSV baselines so the timing
# model matches actual IoT WiFi conditions.
DISNET_PAPER_BW_CAP = 15.0  # Mbit/s – original paper conditions

# BW_NORM_SCALE: normalises raw link-bandwidth (MB/s) to ≈[0,1] in state encoder.
BW_NORM_SCALE = 25.0       # MB/s  (= 200 Mbit/s / 8)

# ──────────────────────────────────────────────
# Environment / action-space limits
# ──────────────────────────────────────────────
# MAX_GROUPS and MAX_CHUNKS are pure capacity ceilings – they define the
# size of the action vector, NOT a required minimum.  The agent freely
# learns how many groups (1 … MAX_GROUPS) and how many chunks
# (1 … MAX_CHUNKS) minimise latency.  Groups / chunks beyond the
# agent-chosen active count are zeroed out at decode time.
MAX_GROUPS = 6          # max vertical-split groups
MAX_CHUNKS = MAX_NODES  # max horizontal chunks per group
MAX_PIPELINE_DEPTH = MAX_GROUPS

# ──────────────────────────────────────────────
# Latency model (matching DiSNet conventions)
# ──────────────────────────────────────────────
DEVICE_PACE_RATE = 1    # Use raw LUT timings for more realistic absolute latency.
                        # Applied only to transfer times (not compute), mirroring
                        # DiSNet's  ``fowrd_trans_time /= device_pace_rate``.
                        # Compute time uses CPU-profiled layer_profiles directly
                        # (profiling.py --device cpu), which approximate IoT speed.
                        # NOTE: profiles must be regenerated with --device cpu.

# Device scaling realism: heterogeneous devices have diminishing returns.
# effective_speedup = 1 + DEVICE_SCALING_DIMINISHING_RETURN * (node_weight - 1)
# Ranges: 0.0 (perfect linear scaling) to 1.0 (no speedup from heterogeneity).
DEVICE_SCALING_DIMINISHING_RETURN = 0.4

# Fixed overheads (ms) — account for setup, sync, and network stack costs.
# These are added independently per group/hop and are NOT scaled by device speed.
OVERHEAD_REMOTE_NODE_SETUP = 5.0   # per remote worker: connection, GPU memory alloc, etc.
OVERHEAD_PER_CHUNK = 1.5            # per chunk: packing/unpacking, serialization overhead
OVERHEAD_PER_DATA_TRANSFER = 0.5    # per send or recv operation: network stack latency

# ──────────────────────────────────────────────
# Reward
# ──────────────────────────────────────────────
ALPHA = 5.0             # reward = -ALPHA * log(latency_ms)
CONNECTIVITY_PENALTY_BETA = 30.0   # penalty per disconnected hub-worker pair — firm enough to discourage ✗conn without killing early exploration

# Curriculum connectivity penalty annealing
# Ramps linearly from START to END over WARMUP_STEPS, then holds at END.
# Low early → allows G=3/4 exploration; high late → enforces robustness.
CONN_PENALTY_START        = 5.0        # very low: G=3+ exploration in early rollouts
CONN_PENALTY_END          = 50.0       # high: strong robustness enforcement at convergence
CONN_PENALTY_WARMUP_STEPS = 500_000    # GNN finds connected plans faster; halved from 1M
MIN_DISTINCT_NODES = 2          # hub + at least 1 worker always required
# SINGLE_NODE_PENALTY must exceed the latency advantage of hub-only.
# Best hub-only (lat≈7ms): base=-9.7, so total=-9.7-P-26.2.
# Worst reasonable 2-split (lat=50 s): base=-54, mp=0, bonuses=+7 → -47.
# P=140 keeps hub-only plans strongly dominated after realism updates.
SINGLE_NODE_PENALTY = 140.0     # stronger penalty to avoid low-diversity local minima
WORKER_DIVERSITY_PENALTY = 0.0   # disabled — per-group memory penalty now drives splitting

# ── Memory constraint (IoT device RAM limit) ──────────────────────────────
# VGG16 peak activation memory ≈ 500 MB total; a weak IoT device typically
# has 128–256 MB free → can hold at most ~10/21 layers at once.
# If any node is assigned more than MAX_LAYERS_PER_NODE layers across all
# groups it participates in, a proportional penalty is applied.
MAX_LAYERS_PER_NODE    = 7      # reference only — env uses dynamic threshold per topology
MEMORY_OVERLOAD_PENALTY = 200.0 # strong enough that even 1 overloaded node forces higher G
# Dynamic threshold: NUM_LAYERS / ceil(sqrt(num_nodes))
#   N=3,4: threshold=10.5 → G=2 penalty-free  (latency decides G=2 vs G=3)
#   N=5–9: threshold=7.0  → G=3 penalty-free  (G=2: ~33/node penalty)
#   N=10:  threshold=5.25 → G=4 penalty-free  (G=3: ~17/node, G=2: ~50/node)
# Above the topology-appropriate floor, latency alone decides the optimal G.

# Exploration bonuses
NODE_UTIL_BONUS  = 25.0  # incentivise horizontal workers — stronger signal for N=7-10
VSPLIT_BONUS     = 0.0   # not needed — memory penalty drives G≥3

# ──────────────────────────────────────────────
# Discrete action space
# ──────────────────────────────────────────────
N_VERT_WEIGHTS = 8      # vertical-split weight bins (per group: 0-7)
BW_CONNECTED_THRESHOLD = 1.0  # MB/s – above this = connected edge

# ──────────────────────────────────────────────
# PPO hyper-parameters
# ──────────────────────────────────────────────
PPO_LR = 3e-4                   # initial learning rate (annealed linearly to 0)
PPO_GAMMA = 1.0                 # discount (1.0 for one-step episodes)
PPO_GAE_LAMBDA = 1.0            # GAE lambda (unused in one-step, kept for generality)
PPO_CLIP_EPS = 0.2              # clipping epsilon
PPO_ENTROPY_COEFF = 0.06         # GNN structural features prevent collapse without aggressive entropy;
                                 # 0.12 was MLP-specific fix for G=2 local-optimum
PPO_VALUE_COEFF = 0.5           # value loss weight
PPO_MAX_GRAD_NORM = 0.5         # gradient clipping
PPO_EPOCHS = 4                  # update epochs per rollout
PPO_BATCH_SIZE = 512            # larger batches → more topology diversity per GNN gradient step
NUM_ROLLOUT_STEPS = 512         # steps collected per rollout
TOTAL_TIMESTEPS = 6_000_000     # total training steps (increased for 553-dim obs + 400-network diversity)

# ──────────────────────────────────────────────
# Training
# ──────────────────────────────────────────────
SEED = 42
LOG_INTERVAL = 10               # log every N rollouts
EVAL_EPISODES = 50              # episodes for evaluation
DEVICE = "cpu"                  # "cuda" if GPU available

# ──────────────────────────────────────────────
# Logging
# ──────────────────────────────────────────────
LOG_DIR = PROJECT_ROOT / "logs"
LOG_DIR.mkdir(parents=True, exist_ok=True)
