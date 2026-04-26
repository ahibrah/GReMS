#!/bin/bash
#SBATCH --job-name=sparl_K11
#SBATCH --output=logs/slurm_SPARL_K11_%j.out
#SBATCH --error=logs/slurm_SPARL_K11_%j.err
#SBATCH --ntasks=1
#SBATCH --partition=disco.med
#SBATCH --gres=gpu:1
#SBATCH --nodelist=tikgpu05,tikgpu06,tikgpu07,tikgpu09
#SBATCH --mem=32G
#SBATCH --time=47:59:00

# SPARL-K11: aggressive G-E dynamics to force genuine online adaptation.
#   GE_TRANS_GB=0.20   (vs 0.10 in K9) — links degrade twice as often
#   GE_BW_BAD_FACTOR: 0.05–0.15 (vs 0.30–0.50) — BAD state near-zero BW
#   Steady-state P(BAD) = 0.20/(0.20+0.40) = 33% (vs 20%)
#   Combined effect: bad links are frequent and crippling, forcing the agent
#   to actively avoid degraded links and switch hubs/workers mid-episode.
#   All other hyperparams identical to K9.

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

# Aggressive G-E parameters — override config.py defaults via env vars
export GE_TRANS_GB=0.20
export GE_TRANS_BG=0.40
export GE_BW_BAD_FACTOR_MIN=0.05
export GE_BW_BAD_FACTOR_MAX=0.15

cd RL_SL
mkdir -p logs checkpoints/variable_networks_SPARL_K11 results

CKPT_DIR="variable_networks_SPARL_K11"
LATEST_CKPT="checkpoints/${CKPT_DIR}/sparl_latest.pt"

if [ -f "${LATEST_CKPT}" ]; then
    echo "Resume checkpoint found: ${LATEST_CKPT}"
    RESUME_FLAG="--resume ${LATEST_CKPT}"
else
    echo "No resume checkpoint — starting from scratch."
    RESUME_FLAG=""
fi

python3 train_SPARL.py \
    --run-id K11 \
    --variable-networks \
    --topology-models rgg \
    --timesteps 30000000 \
    --rollout 512 \
    --batch-size 512 \
    --lr 3e-4 \
    --seed 1337 \
    --device cuda \
    --offline \
    --entropy-coeff 0.02 \
    --clip-eps 0.1 \
    --eval-interval 200000 \
    --wandb-project sparl \
    --wandb-run-name "SPARL-K11" \
    ${RESUME_FLAG}

python3 plot_learning_curves.py \
    --curve "checkpoints/${CKPT_DIR}/learning_curve.csv" \
    --run-name SPARL-K11 \
    --smooth 0.3 \
    --out-dir plots/learning_curves_SPARL_K11

echo "Completed at: $(date)"
echo "======================================================================"
