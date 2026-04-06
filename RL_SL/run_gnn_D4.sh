#!/bin/bash
#SBATCH --job-name=rl_gnn_D4
#SBATCH --output=logs/slurm_gnn_D4_%j.out
#SBATCH --error=logs/slurm_gnn_D4_%j.err
#SBATCH --ntasks=1
#SBATCH --partition=disco.med
#SBATCH --gres=gpu:1
#SBATCH --constraint="geforce_rtx_3090|titan_rtx|tesla_v100"
#SBATCH --mem=32G
#SBATCH --time=47:59:00

# Run D4: high LR + high entropy + longer run
#   Changes vs C: BA topology, log-uniform BW(5-200), hub compute bias,
#                 masked mean pooling, 3 GNN layers, weighted sampling (2× n≥7)
#   lr=3e-4  entropy=0.08  clip=0.2  15M steps
#   Hypothesis: high LR converges fast on easy graphs (3-6 nodes); high entropy
#               prevents early collapse on hard graphs (7-10 nodes); 15M steps
#               allows the plateau seen at 3-4M in B/C to break through as
#               weighted sampling keeps feeding hard-graph gradients.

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
mkdir -p logs checkpoints/variable_networks_gnn_D4

RUN_TAG="varnet-gnn-D4-$(date +%Y%m%d-%H%M)"
CKPT_DIR="variable_networks_gnn_D4"
BEST_REL="${CKPT_DIR}/${RUN_TAG}_best.pt"
FINAL_REL="${CKPT_DIR}/${RUN_TAG}_final.pt"
LATEST_CKPT="checkpoints/${CKPT_DIR}/ppo_latest.pt"

echo "Run tag: ${RUN_TAG}"
if [ -f "${LATEST_CKPT}" ]; then
    echo "Resume checkpoint found: ${LATEST_CKPT}"
    RESUME_FLAG="--resume ${LATEST_CKPT}"
else
    echo "No resume checkpoint — starting from scratch."
    RESUME_FLAG=""
fi

echo ""
echo "======================================================================"
echo "Step 1: Train GNN-D4  lr=3e-4  entropy=0.08  clip=0.2  15M steps"
echo "======================================================================"
python3 train.py \
    --variable-networks \
    --timesteps 15000000 \
    --rollout 512 \
    --lr 3e-4 \
    --seed 42 \
    --device cuda \
    --offline \
    --entropy-coeff 0.08 \
    --clip-eps 0.2 \
    --best-model-path "${BEST_REL}" \
    --final-model-path "${FINAL_REL}" \
    --wandb-project rl-gnn \
    --wandb-run-name "${RUN_TAG}" \
    ${RESUME_FLAG}

echo ""
echo "======================================================================"
echo "Step 2: Evaluate on variable-topology TEST graphs"
echo "======================================================================"
python3 evaluate.py \
    --variable-networks \
    --model "checkpoints/${BEST_REL}" \
    --episodes 100 \
    --verbose \
    --device cuda \
    --offline \
    --plot-dir plots/variable_networks_gnn_D4

echo ""
echo "Completed at: $(date)"
echo "Best model: checkpoints/${BEST_REL}"
echo "======================================================================"
