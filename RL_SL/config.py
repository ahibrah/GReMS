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

# Profiling file paths (JSON)
LAYER_PROFILE_PATH = PROFILE_DIR / "layer_profiles.json"
NODE_PROFILE_PATH = PROFILE_DIR / "node_profiles.json"
LINK_PROFILE_PATH = PROFILE_DIR / "link_profiles.json"

# Trained model checkpoint
CHECKPOINT_DIR = PROJECT_ROOT / "checkpoints"
CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
BEST_MODEL_PATH = CHECKPOINT_DIR / "ppo_best.pt"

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
# IoT network
# ──────────────────────────────────────────────
NUM_NODES = 10                      # number of IoT / edge nodes (matches DiSNet networks)
DEFAULT_COMP_POWERS = [4, 2, 4, 8, 4, 2, 8, 7, 6, 9]   # from DiSNet network0 node caps
DEFAULT_TRANS_POWERS = [1.0, 1.0, 1.0, 1.0, 1.0,
                        1.0, 1.0, 1.0, 1.0, 1.0]        # normalised (bandwidth from graph)

# ── DiSNet network comparison mode ──
# Paths to all 4 DiSNet NetworkX graphs for direct comparison.
DISNET_NETWORKS_DIR = PROJECT_ROOT.parent / "networks"
DISNET_GRAPH_PATHS = [
    DISNET_NETWORKS_DIR / f"network{i}.txt" for i in range(4)
]
DISNET_GRAPH_PATH = DISNET_GRAPH_PATHS[0]   # default (backward compat)
DISNET_BW_CAP = 15.0   # max bandwidth cap (Mbit/s), matching DiSNet's throughput_cap

# ──────────────────────────────────────────────
# Environment / action-space limits
# ──────────────────────────────────────────────
MAX_GROUPS = 6          # max vertical-split groups (blocks of consecutive layers)
MAX_CHUNKS = NUM_NODES  # max horizontal-split chunks per group (≤ NUM_NODES;
                        # more chunks than nodes just causes same-node
                        # sequential execution with no benefit)
MAX_PIPELINE_DEPTH = MAX_GROUPS   # pipeline stages

# ──────────────────────────────────────────────
# Latency model (matching DiSNet conventions)
# ──────────────────────────────────────────────
DEVICE_PACE_RATE = 10   # IoT devices ~10× slower than profiling GPU
                        # (same value used by DiSNet, see configurations.py)
# FLOPS_PER_MS = 15_000_000  # (unused) FLOPs-per-ms calibration constant.
                              # We use real GPU-measured forward_time_ms instead,
                              # matching DiSNet's approach (time.time() measurement).

# ──────────────────────────────────────────────
# Reward
# ──────────────────────────────────────────────
ALPHA = 5.0             # reward = -ALPHA * log(latency_ms)
                        # Higher alpha → bigger reward differences → stronger gradients
CONNECTIVITY_PENALTY_BETA = 0.5  # penalty per disconnected hub-worker pair

# ── Splitting enforcement ──
# Hard constraint: at least MIN_GROUPS active vertical groups.
# This ensures the model is always partitioned into multiple segments.
MIN_GROUPS = 4                  # at least 4 active vertical groups (matching DiSNet)

# Minimum horizontal chunks per active group.
# Forces at least 2 chunks so horizontal splitting actually happens.
# The agent learns the OPTIMAL number of chunks beyond this minimum.
MIN_CHUNKS_PER_GROUP = 2

# Minimum distinct nodes and worker diversity
MIN_DISTINCT_NODES = 3          # at least 3 distinct nodes must be used
SINGLE_NODE_PENALTY = 10.0      # flat reward penalty when < MIN_DISTINCT_NODES
WORKER_DIVERSITY_PENALTY = 2.0  # penalty per group where all chunks go to same node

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
PPO_ENTROPY_COEFF = 0.01         # entropy bonus — increased for better exploration
                                 # across different hub choices per network
PPO_VALUE_COEFF = 0.5           # value loss weight
PPO_MAX_GRAD_NORM = 0.5         # gradient clipping
PPO_EPOCHS = 4                  # update epochs per rollout
PPO_BATCH_SIZE = 64             # mini-batch size
NUM_ROLLOUT_STEPS = 512         # steps collected per rollout
TOTAL_TIMESTEPS = 500_000       # total training steps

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
