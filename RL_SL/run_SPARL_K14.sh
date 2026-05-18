#!/bin/bash
#SBATCH --job-name=sparl_K14
#SBATCH --output=logs/slurm_SPARL_K14_%j.out
#SBATCH --error=/dev/null
#SBATCH --ntasks=1
#SBATCH --partition=disco.med
#SBATCH --gres=gpu:1
#SBATCH --exclude=tikgpu02,tikgpu03
#SBATCH --mem=32G
#SBATCH --time=47:59:00

# SPARL-K14: moderate G-E + entropy=0.02, no fixed seed.
#   GB=0.15, BAD BW=15-25% — threads the needle between:
#     K9/K10 (gentle: GB=0.10, BAD=30-50%) which fails n=4, and
#     K11/K12 (aggressive: GB=0.20, BAD=5-15%) which over-reacts on n=20.
#   No seed: avoids luck-of-initialization dependence observed in K9/K11 (seed 1337).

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

# Moderate G-E
export GE_TRANS_GB=0.15
export GE_TRANS_BG=0.40
export GE_BW_BAD_FACTOR_MIN=0.15
export GE_BW_BAD_FACTOR_MAX=0.25

cd RL_SL
mkdir -p logs checkpoints/variable_networks_SPARL_K14 results

CKPT_DIR="variable_networks_SPARL_K14"
LATEST_CKPT="checkpoints/${CKPT_DIR}/sparl_latest.pt"

if [ -f "${LATEST_CKPT}" ]; then
    echo "Resume checkpoint found: ${LATEST_CKPT}"
    RESUME_FLAG="--resume ${LATEST_CKPT}"
else
    echo "No resume checkpoint — starting from scratch."
    RESUME_FLAG=""
fi

python3 train_SPARL.py \
    --run-id K14 \
    --variable-networks \
    --topology-models rgg \
    --timesteps 30000000 \
    --rollout 512 \
    --batch-size 512 \
    --lr 3e-4 \
    --device cuda \
    --offline \
    --entropy-coeff 0.02 \
    --clip-eps 0.1 \
    --eval-interval 200000 \
    --wandb-project sparl \
    --wandb-run-name "SPARL-K14" \
    ${RESUME_FLAG}

python3 plot_learning_curves.py \
    --curve "checkpoints/${CKPT_DIR}/learning_curve.csv" \
    --run-name SPARL-K14 \
    --smooth 0.3 \
    --out-dir plots/learning_curves_SPARL_K14

echo "Completed at: $(date)"
echo "======================================================================"
