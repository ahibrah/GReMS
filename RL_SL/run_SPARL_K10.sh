#!/bin/bash
#SBATCH --job-name=sparl_K10
#SBATCH --output=logs/slurm_SPARL_K10_%j.out
#SBATCH --error=/dev/null
#SBATCH --ntasks=1
#SBATCH --partition=disco.med
#SBATCH --gres=gpu:1
#SBATCH --exclude=tikgpu02,tikgpu03
#SBATCH --mem=32G
#SBATCH --time=47:59:00

# SPARL-K10: entropy=0.03 with G-E chain fix.
#   G-E fix: link BW Markov chain accumulates state across episodes (set_base_bw).
#   entropy=0.03 bridges K5's stable 0.02 and K7's collapsed 0.05 — moderate
#   exploration with more realistic dynamic channel conditions.
#   Config: entropy=0.03  clip=0.1  value_coeff=0.5  lr=3e-4  seed=1042  30M steps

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
mkdir -p logs checkpoints/variable_networks_SPARL_K10 results

CKPT_DIR="variable_networks_SPARL_K10"
LATEST_CKPT="checkpoints/${CKPT_DIR}/sparl_latest.pt"

if [ -f "${LATEST_CKPT}" ]; then
    echo "Resume checkpoint found: ${LATEST_CKPT}"
    RESUME_FLAG="--resume ${LATEST_CKPT}"
else
    echo "No resume checkpoint — starting from scratch."
    RESUME_FLAG=""
fi

python3 train_SPARL.py \
    --run-id K10 \
    --variable-networks \
    --topology-models rgg \
    --timesteps 30000000 \
    --rollout 512 \
    --batch-size 512 \
    --lr 3e-4 \
    --seed 1042 \
    --device cuda \
    --offline \
    --entropy-coeff 0.03 \
    --clip-eps 0.1 \
    --eval-interval 200000 \
    --wandb-project sparl \
    --wandb-run-name "SPARL-K10" \
    ${RESUME_FLAG}

python3 plot_learning_curves.py \
    --curve "checkpoints/${CKPT_DIR}/learning_curve.csv" \
    --run-name SPARL-K10 \
    --smooth 0.3 \
    --out-dir plots/learning_curves_SPARL_K10

echo "Completed at: $(date)"
echo "======================================================================"
