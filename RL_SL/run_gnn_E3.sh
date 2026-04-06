#!/bin/bash
#SBATCH --job-name=rl_gnn_E3
#SBATCH --output=logs/slurm_gnn_E3_%j.out
#SBATCH --error=logs/slurm_gnn_E3_%j.err
#SBATCH --ntasks=1
#SBATCH --partition=disco.med
#SBATCH --gres=gpu:1
#SBATCH --nodelist=tikgpu06
#SBATCH --mem=32G
#SBATCH --time=47:59:00

# Run E3: fast mixed-topology training (mirrors D4 hyperparams on mixed data)
#   Topologies: BA + WS + RGG + ER  (equal family weight, 2× size weight for n≥7)
#   lr=3e-4  entropy=0.08  clip=0.2  15M steps
#   Hypothesis: higher LR speeds up convergence on the larger mixed dataset;
#               entropy=0.08 prevents topology-specific collapse; same steps as E2
#               to isolate the LR effect.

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
mkdir -p logs checkpoints/variable_networks_gnn_E3

RUN_TAG="varnet-gnn-E3-$(date +%Y%m%d-%H%M)"
CKPT_DIR="variable_networks_gnn_E3"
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
echo "Step 1: Train GNN-E3  lr=3e-4  entropy=0.08  clip=0.2  15M steps"
echo "         Mixed topology: BA + WS + RGG + ER"
echo "======================================================================"
python3 train.py \
    --variable-networks \
    --topology-models ba ws rgg er \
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
echo "Step 2: Evaluate on BA test graphs"
echo "======================================================================"
python3 evaluate.py \
    --variable-networks \
    --model "checkpoints/${BEST_REL}" \
    --episodes 100 \
    --device cuda \
    --offline \
    --plot-dir plots/variable_networks_gnn_E3 \
    --save-json results/E3_ba.json

echo ""
echo "======================================================================"
echo "Step 3: Evaluate on WS / RGG / ER test graphs"
echo "======================================================================"
for TOPO in ws rgg er; do
    python3 evaluate.py \
        --variable-networks \
        --model "checkpoints/${BEST_REL}" \
        --topology-tag test \
        --networks-dir "variable_networks_${TOPO}" \
        --episodes 100 \
        --device cuda \
        --offline \
        --plot-dir "plots/variable_networks_gnn_E3_${TOPO}" \
        --save-json "results/E3_${TOPO}.json"
done

echo ""
echo "Completed at: $(date)"
echo "Best model: checkpoints/${BEST_REL}"
echo "======================================================================"
