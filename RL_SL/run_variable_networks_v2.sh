#!/bin/bash
#SBATCH --job-name=disnet_variable_v2
#SBATCH --output=logs/slurm_variable_v2_%j.out
#SBATCH --error=logs/slurm_variable_v2_%j.err
#SBATCH --ntasks=1
#SBATCH --gpus=1
#SBATCH --account=projects
#SBATCH --mem=16G
#SBATCH --time=12:00:00
#SBATCH --nodelist=studgpu-node01

# Retrain PPO after latency-model realism updates.
# This run keeps checkpoints separate from the previous model for clean comparison.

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

RUN_TAG="varnet-v3-$(date +%Y%m%d-%H%M)"
BEST_REL="variable_networks_v2/${RUN_TAG}_best.pt"
FINAL_REL="variable_networks_v2/${RUN_TAG}_final.pt"

echo "Training run tag: ${RUN_TAG}"
echo "Best checkpoint: checkpoints/${BEST_REL}"

echo ""
echo "======================================================================"
echo "Step 1: Train PPO (v2) on variable topologies"
echo "  - timesteps: 3,000,000"
echo "  - lr: 2e-4"
echo "  - entropy: 0.06"
echo "  - clip-eps: 0.15"
echo "======================================================================"
python3 train.py \
    --variable-networks \
    --timesteps 3000000 \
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
    --wandb-run-name "${RUN_TAG}"

echo ""
echo "======================================================================"
echo "Step 2: Evaluate v2 checkpoint on variable-topology TEST graphs"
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
echo "Step 3: Evaluate v2 checkpoint on original DiSNet networks"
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
