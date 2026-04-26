#!/bin/bash
#SBATCH --job-name=sparl_ent_smoke
#SBATCH --output=logs/slurm_SPARL_entropy_smoke_%j.out
#SBATCH --error=logs/slurm_SPARL_entropy_smoke_%j.err
#SBATCH --ntasks=1
#SBATCH --partition=disco.med
#SBATCH --gres=gpu:1
#SBATCH --exclude=tikgpu02,tikgpu03
#SBATCH --mem=32G
#SBATCH --time=01:00:00

# G-E dynamics + double-normalization fix smoke test.
# Fix 1: G-E and MMPP advance once per episode (at reset), not every step.
#         Stable channel within episode → critic can predict full return.
# Fix 2: Removed batch-level return normalization from ppo_update().
#         reward_rms already normalises rewards before GAE; the extra batch
#         normalization wiped cross-episode variance → critic predicted constant
#         → v_loss ≈ 1.0 every step → no baseline → REINFORCE only.
# Config matches K4 (entropy=0.02, clip=0.1) exactly.

set -e

echo "======================================================================"
echo "Job ID:    $SLURM_JOB_ID"
echo "Node:      $SLURM_NODELIST"
echo "Start:     $(date)"
echo "======================================================================"

cd ~/DiSNet
eval "$(/itet-stor/$USER/net_scratch/conda/bin/conda shell.bash hook)"
conda activate RL_SL

export WANDB_DIR="/scratch/${USER}/wandb_dir"
export WANDB_CACHE_DIR="${WANDB_DIR}/.cache"
mkdir -vp "${WANDB_CACHE_DIR}"

cd RL_SL
mkdir -p logs checkpoints/variable_networks_SPARL_ge_v2_smoke results

python3 train_SPARL.py \
    --run-id ge_v2_smoke \
    --variable-networks \
    --topology-models rgg \
    --timesteps 200000 \
    --rollout 512 \
    --batch-size 512 \
    --lr 3e-4 \
    --seed 42 \
    --device cuda \
    --offline \
    --entropy-coeff 0.02 \
    --clip-eps 0.1 \
    --eval-interval 100000 \
    --wandb-project sparl \
    --wandb-run-name "SPARL-ge-v2-smoke"

echo "Completed at: $(date)"
echo "======================================================================"
