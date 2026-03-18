#!/bin/bash

#SBATCH --job-name=rl_disnet_net
#SBATCH --time=03:00:00
#SBATCH --account=projects
#SBATCH --output=logs/slurm_disnet_%j.out
#SBATCH --error=logs/slurm_disnet_%j.err
#SBATCH --gpus=1
#SBATCH --mem=16G

# ──────────────────────────────────────────────────
# Train the RL agent on DiSNet's exact network topology
# (10-node sparse mesh from networks/network0.txt)
# for direct apple-to-apple comparison.
# ──────────────────────────────────────────────────

echo "======================================================================"
echo "Job ID: $SLURM_JOB_ID"
echo "Job Name: $SLURM_JOB_NAME"
echo "Node: $SLURM_NODELIST"
echo "Start Time: $(date)"
echo "======================================================================"

cd /work/projects/ahibrahim/DiSNet
source Split_Learning_linux/bin/activate

echo "Python: $(python3 --version)"
nvidia-smi
python3 -c "import torch; print(f'CUDA: {torch.cuda.is_available()}')"

cd RL_SL

# Profiling step intentionally skipped:
# data/offline_profiles/layer_profiles.json already holds Jetson-calibrated
# values. Running profiling.py here would overwrite it with live server-GPU
# timings, making state features inconsistent with the Jetson-LUT reward.

echo ""
echo "======================================================================"
echo "Step 1: Training PPO on ALL 4 DiSNet networks (1M steps, BW=15 Mbit/s)..."
echo "  state_dim=342  reward=Jetson-LUT  BW=DISNET_PAPER_BW_CAP=15 Mbit/s"
echo "======================================================================"
python3 train.py --timesteps 1000000 --device cuda --offline --all-networks

echo ""
echo "======================================================================"
echo "Step 2: Evaluation on ALL 4 DiSNet networks..."
echo "======================================================================"
python3 evaluate.py --episodes 200 --verbose --device cuda --offline --all-networks

echo ""
echo "======================================================================"
echo "Job completed at: $(date)"
echo "======================================================================"
