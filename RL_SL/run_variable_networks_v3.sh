#!/bin/bash
#SBATCH --job-name=disnet_variable_v3
#SBATCH --output=logs/slurm_variable_v3_%j.out
#SBATCH --error=logs/slurm_variable_v3_%j.err
#SBATCH --ntasks=1
#SBATCH --gpus=1
#SBATCH --account=projects
#SBATCH --mem=32G
#SBATCH --time=48:00:00
#SBATCH --nodelist=studgpu-node01

# v3 training run – applied fixes for the G=2 local-optimum collapse and
# topology-blind policy observed in jobs 40072/40081:
#
#   1. Network dataset:  400 train (50×8 sizes: 3-10) + 80 test (10×8) + 10 test-20n
#   2. Reward landscape: uncapped vsplit_bonus, higher diversity_penalty (12), NODE_UTIL=3
#   3. Exploration:      entropy_coeff 0.06 (GNN; was 0.12 MLP), clip_eps 0.15
#   4. State encoding:   network-ID one-hot → structural graph features (no memorisation)
#   5. Scale:            5 M steps (vs 3 M), 32 GB RAM for 400 envs

set -e

echo "======================================================================"
echo "Job ID:    $SLURM_JOB_ID"
echo "Job Name:  $SLURM_JOB_NAME"
echo "Node:      $SLURM_NODELIST"
echo "Start:     $(date)"
echo "======================================================================"

cd /work/projects/ahibrahim/DiSNet
source Split_Learning_linux/bin/activate
cd RL_SL

RUN_TAG="varnet-gnn-$(date +%Y%m%d-%H%M)"
BEST_REL="variable_networks_gnn/${RUN_TAG}_best.pt"
FINAL_REL="variable_networks_gnn/${RUN_TAG}_final.pt"
LATEST_CKPT="checkpoints/variable_networks_gnn/ppo_latest.pt"

echo "Training run tag: ${RUN_TAG}"
echo "Best checkpoint: checkpoints/${BEST_REL}"
if [ -f "${LATEST_CKPT}" ]; then
    echo "Resume checkpoint found: ${LATEST_CKPT}"
    RESUME_FLAG="--resume ${LATEST_CKPT}"
else
    echo "No resume checkpoint — starting from scratch."
    RESUME_FLAG=""
fi

echo ""
echo "======================================================================"
echo "Step 0: Generate variable-topology networks"
echo "  - Training: sizes 3-10, 50 per size → 400 networks"
echo "  - Test:     sizes 3-10 + 20, 10 per size → 90 test networks"
echo "======================================================================"

# Training networks (no tag — overwrite/extend existing)
python3 generate_variable_networks.py \
    --sizes 3 4 5 6 7 8 9 10 \
    --per-size 50 \
    --seed 42

# Test networks (tagged 'test', separate seed to guarantee distribution shift)
python3 generate_variable_networks.py \
    --sizes 3 4 5 6 7 8 9 10 20 \
    --per-size 10 \
    --tag test \
    --seed 123

echo "Network generation complete."
echo "  Train networks: $(ls variable_networks/varnet_*nodes_[0-9]*.txt 2>/dev/null | wc -l)"
echo "  Test  networks: $(ls variable_networks/varnet_*nodes_test_*.txt 2>/dev/null | wc -l)"

echo ""
echo "======================================================================"
echo "Step 1: Train PPO (v3) on variable topologies"
echo "  - timesteps:    6,000,000"
echo "  - lr:           2e-4"
echo "  - entropy:      0.06  (reduced from 0.12; GNN structural features prevent collapse)"
echo "  - clip-eps:     0.15"
echo "  - vsplit_bonus: uncapped (was capped at 2 extra groups)"
echo "  - diversity_p:  12.0  (was 5.0)"
echo "  - state:        structural graph features (not network-ID one-hot)"
echo "======================================================================"
python3 train.py \
    --variable-networks \
    --timesteps 6000000 \
    --rollout 512 \
    --lr 2e-4 \
    --seed 42 \
    --device cuda \
    --offline \
    --entropy-coeff 0.06 \
    --clip-eps 0.15 \
    --best-model-path "${BEST_REL}" \
    --final-model-path "${FINAL_REL}" \
    --wandb-project disnet-rl \
    --wandb-run-name "${RUN_TAG}" \
    ${RESUME_FLAG}

echo ""
echo "======================================================================"
echo "Step 2: Evaluate v3 checkpoint on variable-topology TEST graphs"
echo "  Phase 1: sizes 3-10 (RL + DiSNet + MODNN)"
echo "  Phase 2: size 20   (RL only)"
echo "======================================================================"
python3 evaluate.py \
    --variable-networks \
    --model "checkpoints/${BEST_REL}" \
    --episodes 100 \
    --verbose \
    --device cuda \
    --offline

echo ""
echo "======================================================================"
echo "Step 3: Evaluate v3 checkpoint on original DiSNet networks"
echo "======================================================================"
python3 evaluate.py \
    --all-networks \
    --model "checkpoints/${BEST_REL}" \
    --episodes 100 \
    --verbose \
    --device cuda \
    --plot-dir plots/disnet_networks

echo ""
echo "Completed at: $(date)"
echo "Best model: checkpoints/${BEST_REL}"
echo "Final model: checkpoints/${FINAL_REL}"
echo "======================================================================"
