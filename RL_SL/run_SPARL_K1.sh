#!/bin/bash
#SBATCH --job-name=sparl_K1
#SBATCH --output=logs/slurm_SPARL_K1_%j.out
#SBATCH --error=logs/slurm_SPARL_K1_%j.err
#SBATCH --ntasks=1
#SBATCH --partition=disco.med
#SBATCH --gres=gpu:1
#SBATCH --nodelist=tikgpu06,tikgpu07,tikgpu09
#SBATCH --mem=32G
#SBATCH --time=47:59:00

# Run SPARL-K1 (fresh restart): entropy=0.03 + clip=0.1 — unexplored grid corner.
#   Grid so far: K2=(0.02,0.2), K3=(0.04,0.2), K4=(0.02,0.1). Missing: (0.03,0.1).
#   Splits difference between K4 (entropy=0.02) and K3 (entropy=0.04) entropy,
#   with clip=0.1 collapse guard. Tests whether intermediate exploration survives
#   long training without the late-stage policy collapse seen in K2 at 6-7M steps.
#   Architecture:  GNNActorCritic  obs_dim=732  (598 + 134 prev_action)
#   MDP:           multi-step  EPISODE_LENGTH=10  GAE γ=0.99 λ=0.95
#   Topology:      RGG only  (Random Geometric Graph — IoT-realistic model)
#   lr=3e-4  entropy=0.03  clip=0.1  batch=512  30M steps
#
#   Evaluation (run_eval_SPARL_K1.sh) covers:
#     RGG (in-distribution)  +  BA / WS / ER (OOD topology)
#     10 MMPP sequences × EPISODE_LENGTH steps per network
#     SPARL vs DiSNet vs MoDNN at every step of every sequence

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
mkdir -p logs checkpoints/variable_networks_SPARL_K1 results

CKPT_DIR="variable_networks_SPARL_K1"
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
echo "Step 1: Train SPARL-K1  lr=3e-4  entropy=0.03  clip=0.1  batch=512  30M steps"
echo "         Dynamic MMPP compute + link BW  |  Topology: RGG only (IoT-realistic)"
echo "======================================================================"
python3 train_SPARL.py \
    --run-id K1 \
    --variable-networks \
    --topology-models rgg \
    --timesteps 30000000 \
    --rollout 512 \
    --batch-size 512 \
    --lr 3e-4 \
    --seed 42 \
    --device cuda \
    --offline \
    --entropy-coeff 0.03 \
    --clip-eps 0.1 \
    --eval-interval 200000 \
    --wandb-project sparl \
    --wandb-run-name "SPARL-K1" \
    ${RESUME_FLAG}

BEST_CKPT="checkpoints/${CKPT_DIR}/sparl_best.pt"

echo ""
echo "======================================================================"
echo "Step 2: Plot learning curves (EMA smoothing alpha=0.3)"
echo "======================================================================"
python3 plot_learning_curves.py \
    --curve "checkpoints/${CKPT_DIR}/learning_curve.csv" \
    --run-name SPARL-K1 \
    --smooth 0.3 \
    --out-dir plots/learning_curves_SPARL_K1

echo ""
echo "======================================================================"
echo "Step 3: Dynamic evaluation — RGG (in-dist) + BA/WS/ER (OOD)"
echo "         Uses evaluate_SPARL.py: 10 MMPP sequences × 10 steps per network"
echo "         At each step SPARL, DiSNet, and MoDNN evaluated on same state"
echo "======================================================================"
bash run_eval_SPARL_K1.sh

echo ""
echo "Completed at: $(date)"
echo "Best model: ${BEST_CKPT}"
echo "======================================================================"
