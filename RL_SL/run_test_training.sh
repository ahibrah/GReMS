#!/bin/bash
#SBATCH --job-name=disnet_test
#SBATCH --output=logs/slurm_test_%j.out
#SBATCH --error=logs/slurm_test_%j.err
#SBATCH --ntasks=1
#SBATCH --gpus=5060ti:1
#SBATCH --account=projects
#SBATCH --mem=16G
#SBATCH --time=00:30:00

# Short smoke-test run: 50k steps, log every rollout.
# Checks that new obs (302-dim), rewards, and hub/worker logging all work.
# Does NOT overwrite the main checkpoints.
#
# Submit:  sbatch run_test_training.sh

echo "======================================================================"
echo "Job ID:    $SLURM_JOB_ID"
echo "Job Name:  $SLURM_JOB_NAME"
echo "Node:      $SLURM_NODELIST"
echo "Start:     $(date)"
echo "======================================================================"

set -e
cd /work/projects/ahibrahim/DiSNet
source Split_Learning_linux/bin/activate

echo "Python:  $(python3 --version)"
nvidia-smi
python3 -c "import torch; print(f'CUDA: {torch.cuda.is_available()}')"

cd RL_SL

echo ""
echo "======================================================================"
echo "Step 1: Generate variable-topology networks (3/5/7/10/20 nodes)..."
echo "======================================================================"
python3 generate_variable_networks.py \
    --sizes 3 5 7 10 20 \
    --per-size 3 \
    --seed 42

echo ""
echo "======================================================================"
echo "Step 2: TEST – Train GNN PPO 25k steps, log every rollout..."
echo "  obs_dim=553  GNNActorCritic  entropy=0.06  clip=0.15"
echo "======================================================================"
python3 train.py \
    --variable-networks \
    --timesteps 25000 \
    --rollout 512 \
    --log-interval 1 \
    --lr 2e-4 \
    --seed 42 \
    --device cuda \
    --offline \
    --entropy-coeff 0.06 \
    --clip-eps 0.15

echo ""
echo "======================================================================"
echo "Test job completed at: $(date)"
echo "Check logs/slurm_test_${SLURM_JOB_ID}.out for hub/worker detail."
echo "======================================================================"
