#!/bin/bash
#SBATCH --job-name=disnet_gnn_B
#SBATCH --output=logs/slurm_gnn_B_%j.out
#SBATCH --error=logs/slurm_gnn_B_%j.err
#SBATCH --ntasks=1
#SBATCH --partition=disco.low
#SBATCH --gres=gpu:titan_rtx:1
#SBATCH --mem=32G
#SBATCH --time=47:59:00

# Run B: higher LR + lower entropy
#   Hypothesis: GNN structural features prevent collapse without high entropy;
#               higher LR converges faster to a good basin.
#   vs baseline: lr 2e-4→3e-4, entropy 0.06→0.03, steps same (6M)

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

export WANDB_DIR=/itet-stor/$USER/net_scratch/wandb
export WANDB_CACHE_DIR=/itet-stor/$USER/net_scratch/wandb_cache
mkdir -p $WANDB_DIR $WANDB_CACHE_DIR

cd RL_SL

mkdir -p logs checkpoints/variable_networks_gnn

RUN_TAG="varnet-gnn-B-$(date +%Y%m%d-%H%M)"
BEST_REL="variable_networks_gnn/${RUN_TAG}_best.pt"
FINAL_REL="variable_networks_gnn/${RUN_TAG}_final.pt"
LATEST_CKPT="checkpoints/variable_networks_gnn/ppo_latest_B.pt"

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
echo "Step 0: Generate variable-topology networks"
echo "======================================================================"
python3 generate_variable_networks.py \
    --sizes 3 4 5 6 7 8 9 10 \
    --per-size 50 \
    --seed 42

python3 generate_variable_networks.py \
    --sizes 3 4 5 6 7 8 9 10 20 \
    --per-size 10 \
    --tag test \
    --seed 123

echo ""
echo "======================================================================"
echo "Step 1: Train GNN-B  lr=3e-4  entropy=0.03  clip=0.15  6M steps"
echo "======================================================================"
python3 train.py \
    --variable-networks \
    --timesteps 6000000 \
    --rollout 512 \
    --lr 3e-4 \
    --seed 42 \
    --device cuda \
    --offline \
    --entropy-coeff 0.03 \
    --clip-eps 0.15 \
    --best-model-path "${BEST_REL}" \
    --final-model-path "${FINAL_REL}" \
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
    --offline

echo ""
echo "Completed at: $(date)"
echo "Best model: checkpoints/${BEST_REL}"
echo "======================================================================"
