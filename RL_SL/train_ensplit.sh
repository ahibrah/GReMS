#!/bin/bash
#SBATCH --job-name=train_ensplit
#SBATCH --output=logs/slurm_train_ensplit_%j.out
#SBATCH --error=logs/slurm_train_ensplit_%j.out
#SBATCH --ntasks=1
#SBATCH --nodelist=tikgpu06,tikgpu07,tikgpu09
#SBATCH --gres=gpu:1
#SBATCH --mem=8G
#SBATCH --time=47:59:00

# EnSplit DDQN training — 1500 episodes, Table II hyperparameters.
# Paper reports ~8 h on RTX 3090; our LUT-based env should be faster.

set -e

echo "======================================================================"
echo "Job ID:    $SLURM_JOB_ID"
echo "Job Name:  $SLURM_JOB_NAME"
echo "Node:      $SLURM_NODELIST"
echo "Start:     $(date)"
echo "======================================================================"

cd ~/DiSNet
eval "$(/itet-stor/$USER/net_scratch/conda/bin/conda shell.bash hook)"
conda activate RL_SL

cd RL_SL
mkdir -p logs checkpoints/ensplit

echo ""
echo "======================================================================"
echo "Training EnSplit DDQN (1500 episodes, Table II hyperparameters)"
echo "======================================================================"
python3 train_ensplit.py \
    --episodes            1500 \
    --eps-decay-episodes  1100 \
    --seed                42 \
    --checkpoint-dir      checkpoints/ensplit

echo ""
echo "Checkpoints saved to:"
echo "  checkpoints/ensplit/ensplit_best.pt"
echo "  checkpoints/ensplit/ensplit_final.pt"
echo "  checkpoints/ensplit/learning_curve.csv"
echo ""
echo "Completed at: $(date)"
echo "======================================================================"
