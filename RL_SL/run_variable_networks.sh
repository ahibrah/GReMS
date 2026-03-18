#!/bin/bash
#SBATCH --job-name=disnet_variable_networks
#SBATCH --output=logs/slurm_variable_%j.out
#SBATCH --error=logs/slurm_variable_%j.err
#SBATCH --ntasks=1
#SBATCH --gpus=1
#SBATCH --account=projects
#SBATCH --mem=16G
#SBATCH --time=06:00:00
#SBATCH --nodelist=studgpu-node01

# Train PPO agent on variable-topology networks (3/5/7/10 nodes)
# and evaluate on unseen 20-node topologies.
#
# Submit:  sbatch run_variable_networks.sh
# Checkpoint saved to:  RL_SL/checkpoints/variable_networks/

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

# Networks (variable_networks/) were already generated with:
#   python3 generate_variable_networks.py --sizes 3 5 7 10 20 --per-size 3 --seed 42
#   python3 generate_variable_networks.py --sizes 3 5 7 10 20 --per-size 3 --seed 99 --tag test
# Skipping regeneration to preserve existing files.

echo ""
echo "======================================================================"
echo "Step 1: Train PPO on variable topologies (3M steps, GPU)..."
echo "  Reward: node_util_bonus + vsplit_bonus, entropy=0.05"
echo "======================================================================"
python3 train.py \
    --variable-networks \
    --timesteps 3000000 \
    --rollout 512 \
    --lr 3e-4 \
    --seed 42 \
    --device cuda \
    --offline \
    --wandb-project disnet-rl \
    --wandb-run-name "varnet-3M-$(date +%Y%m%d-%H%M)"

echo ""
echo "Checkpoint saved to: checkpoints/variable_networks/"

echo ""
echo "======================================================================"
echo "Step 2: Evaluate on variable-topology TEST graphs (2-phase)..."
echo "  Phase 1: RL + DiSNet + MODNN on small TEST graphs (3/5/7/10n, tag=test)"
echo "  Phase 2: RL only on large TEST graphs (20n, tag=test)"
echo "  Plots → plots/variable_networks/"
echo "======================================================================"
python3 evaluate.py \
    --variable-networks \
    --episodes 100 \
    --verbose \
    --device cuda \
    --offline

echo ""
echo "======================================================================"
echo "Step 3: Evaluate on original DiSNet networks (network0-3)..."
echo "  Checkpoint: checkpoints/variable_networks/ppo_best.pt"
echo "  Plots → plots/disnet_networks/"
echo "======================================================================"
python3 evaluate.py \
    --all-networks \
    --model checkpoints/variable_networks/ppo_best.pt \
    --episodes 100 \
    --verbose \
    --device cuda \
    --plot-dir plots/disnet_networks

echo ""
echo "Plots saved to:"
echo "  Variable-topology eval : plots/variable_networks/"
echo "  DiSNet network eval    : plots/disnet_networks/"
echo "======================================================================"
echo "Job completed at: $(date)"
echo "======================================================================"
