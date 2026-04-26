#!/bin/bash
#SBATCH --job-name=sparl_K12
#SBATCH --output=logs/slurm_SPARL_K12_%j.out
#SBATCH --error=/dev/null
#SBATCH --ntasks=1
#SBATCH --partition=disco.med
#SBATCH --gres=gpu:1
#SBATCH --exclude=tikgpu02,tikgpu03
#SBATCH --mem=32G
#SBATCH --time=47:59:00

# SPARL-K12: aggressive G-E (same as K11) + entropy=0.03
#   Identical dynamics to K11 (GE_TRANS_GB=0.20, BAD BW=0.05-0.15, RGG only).
#   Moderate entropy (0.03) between K11 (0.02) and the failed 0.05 run.
#   K11 vs K12 cleanly isolates the effect of entropy on adaptive behaviour.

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

# Aggressive G-E — same as K11
export GE_TRANS_GB=0.20
export GE_TRANS_BG=0.40
export GE_BW_BAD_FACTOR_MIN=0.05
export GE_BW_BAD_FACTOR_MAX=0.15

cd RL_SL
mkdir -p logs checkpoints/variable_networks_SPARL_K12 results

CKPT_DIR="variable_networks_SPARL_K12"
LATEST_CKPT="checkpoints/${CKPT_DIR}/sparl_latest.pt"

if [ -f "${LATEST_CKPT}" ]; then
    echo "Resume checkpoint found: ${LATEST_CKPT}"
    RESUME_FLAG="--resume ${LATEST_CKPT}"
else
    echo "No resume checkpoint — starting from scratch."
    RESUME_FLAG=""
fi

python3 train_SPARL.py \
    --run-id K12 \
    --variable-networks \
    --topology-models rgg \
    --timesteps 30000000 \
    --rollout 512 \
    --batch-size 512 \
    --lr 3e-4 \
    --seed 2048 \
    --device cuda \
    --offline \
    --entropy-coeff 0.03 \
    --clip-eps 0.1 \
    --eval-interval 200000 \
    --wandb-project sparl \
    --wandb-run-name "SPARL-K12" \
    ${RESUME_FLAG}

python3 plot_learning_curves.py \
    --curve "checkpoints/${CKPT_DIR}/learning_curve.csv" \
    --run-name SPARL-K12 \
    --smooth 0.3 \
    --out-dir plots/learning_curves_SPARL_K12

echo "Completed at: $(date)"
echo "======================================================================"
