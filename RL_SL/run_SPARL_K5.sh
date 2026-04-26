#!/bin/bash
#SBATCH --job-name=sparl_K5
#SBATCH --output=logs/slurm_SPARL_K5_%j.out
#SBATCH --error=logs/slurm_SPARL_K5_%j.err
#SBATCH --ntasks=1
#SBATCH --partition=disco.med
#SBATCH --gres=gpu:1
#SBATCH --nodelist=tikgpu06,tikgpu07,tikgpu09
#SBATCH --mem=32G
#SBATCH --time=47:59:00

# SPARL-K5: first run with all fixes applied.
#   Fix 1: G-E and MMPP advance once per episode (at reset) — stable within-episode
#           channel so critic can predict the full discounted return.
#   Fix 2: Removed double return normalisation from ppo_update() — reward_rms in
#           buffer.get() is the single normalisation point; the second pass was
#           wiping cross-episode variance so the critic always predicted a constant.
#   Fix 3: Removed 50k ms latency cap — full log-scale gradient across the entire
#           plan-quality range (1M ms → 8k ms); previously all bad plans were equally
#           unrewarded so latency never improved past the cap plateau.
#   Config: entropy=0.02  clip=0.1  value_coeff=0.5  lr=3e-4  seed=42  30M steps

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

export WANDB_DIR="/scratch/${USER}/wandb_dir"
export WANDB_CACHE_DIR="${WANDB_DIR}/.cache"
mkdir -vp "${WANDB_CACHE_DIR}"

cd RL_SL
mkdir -p logs checkpoints/variable_networks_SPARL_K5 results

CKPT_DIR="variable_networks_SPARL_K5"
LATEST_CKPT="checkpoints/${CKPT_DIR}/sparl_latest.pt"

if [ -f "${LATEST_CKPT}" ]; then
    echo "Resume checkpoint found: ${LATEST_CKPT}"
    RESUME_FLAG="--resume ${LATEST_CKPT}"
else
    echo "No resume checkpoint — starting from scratch."
    RESUME_FLAG=""
fi

python3 train_SPARL.py \
    --run-id K5 \
    --variable-networks \
    --topology-models rgg \
    --timesteps 30000000 \
    --rollout 512 \
    --batch-size 512 \
    --lr 3e-4 \
    --seed 42 \
    --device cuda \
    --offline \
    --entropy-coeff 0.02 \
    --clip-eps 0.1 \
    --eval-interval 200000 \
    --wandb-project sparl \
    --wandb-run-name "SPARL-K5" \
    ${RESUME_FLAG}

python3 plot_learning_curves.py \
    --curve "checkpoints/${CKPT_DIR}/learning_curve.csv" \
    --run-name SPARL-K5 \
    --smooth 0.3 \
    --out-dir plots/learning_curves_SPARL_K5

echo "Completed at: $(date)"
echo "======================================================================"
