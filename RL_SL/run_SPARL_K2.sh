#!/bin/bash
#SBATCH --job-name=sparl_K2
#SBATCH --output=logs/slurm_SPARL_K2_%j.out
#SBATCH --error=logs/slurm_SPARL_K2_%j.err
#SBATCH --ntasks=1
#SBATCH --partition=disco.med
#SBATCH --gres=gpu:1
#SBATCH --nodelist=tikgpu06,tikgpu07,tikgpu09
#SBATCH --mem=32G
#SBATCH --time=47:59:00

# Run SPARL-K2: Low-entropy ablation.
#   Identical to K1 except entropy_coeff 0.06 → 0.02.
#   Research question: does lower exploration pressure help once
#   the MMPP dynamics become predictable across a 10-step episode?
#   Architecture:  GNNActorCritic  obs_dim=732  (598 + 134 prev_action)
#   MDP:           multi-step  EPISODE_LENGTH=10  GAE γ=0.99 λ=0.95
#   Topology:      RGG only  (Random Geometric Graph — IoT-realistic model)
#   lr=3e-4  entropy=0.02  clip=0.2  batch=512  30M steps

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
mkdir -p logs checkpoints/variable_networks_SPARL_K2 results

CKPT_DIR="variable_networks_SPARL_K2"
LATEST_CKPT="checkpoints/${CKPT_DIR}/sparl_latest.pt"

echo "Checkpoint dir: ${CKPT_DIR}"
if [ -f "${LATEST_CKPT}" ]; then
    echo "Resume checkpoint found: ${LATEST_CKPT}"
    RESUME_FLAG="--resume ${LATEST_CKPT}"
else
    echo "No resume checkpoint — starting from scratch."
    RESUME_FLAG=""
fi

echo ""
echo "======================================================================"
echo "Step 1: Train SPARL-K2  lr=3e-4  entropy=0.02  clip=0.2  batch=512  30M steps"
echo "         Dynamic MMPP compute + link BW  |  Topology: RGG only (IoT-realistic)"
echo "======================================================================"
python3 train_SPARL.py \
    --run-id K2 \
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
    --clip-eps 0.2 \
    --eval-interval 200000 \
    --wandb-project sparl \
    --wandb-run-name "SPARL-K2" \
    ${RESUME_FLAG}

BEST_CKPT="checkpoints/${CKPT_DIR}/sparl_best.pt"

echo ""
echo "======================================================================"
echo "Step 2: Plot learning curves (EMA smoothing alpha=0.3)"
echo "======================================================================"
python3 plot_learning_curves.py \
    --curve "checkpoints/${CKPT_DIR}/learning_curve.csv" \
    --run-name SPARL-K2 \
    --smooth 0.3 \
    --out-dir plots/learning_curves_SPARL_K2

echo ""
echo "======================================================================"
echo "Step 3: Dynamic evaluation — RGG (in-dist) + BA/WS/ER (OOD)"
echo "======================================================================"
bash run_eval_SPARL_K2.sh

echo ""
echo "Completed at: $(date)"
echo "Best model: ${BEST_CKPT}"
echo "======================================================================"
