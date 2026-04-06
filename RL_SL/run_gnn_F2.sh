#!/bin/bash
#SBATCH --job-name=rl_gnn_F2
#SBATCH --output=logs/slurm_gnn_F2_%j.out
#SBATCH --error=logs/slurm_gnn_F2_%j.err
#SBATCH --ntasks=1
#SBATCH --partition=disco.med
#SBATCH --gres=gpu:1
#SBATCH --nodelist=tikgpu06
#SBATCH --mem=32G
#SBATCH --time=47:59:00

# Run F2: upper entropy bound — does the entropy improvement trend continue past 0.10?
#   Topologies: BA + WS + RGG + ER  (equal family weight, 2× size weight for n≥7)
#   lr=2e-4  entropy=0.12  clip=0.2  batch=512  25M steps
#   Hypothesis: entropy 0.06→0.08→0.10 consistently improved generalisation in E-series.
#               Tests whether 0.12 continues the trend or causes policy collapse.
#   Changes vs E-series: fixed eval set (15 envs/size, 5 reps), EMA plots.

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
mkdir -p logs checkpoints/variable_networks_gnn_F2

RUN_TAG="varnet-gnn-F2-$(date +%Y%m%d-%H%M)"
CKPT_DIR="variable_networks_gnn_F2"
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
echo "Step 1: Train GNN-F2  lr=2e-4  entropy=0.12  clip=0.2  batch=512  25M steps"
echo "         Mixed topology: BA + WS + RGG + ER"
echo "======================================================================"
python3 train.py \
    --variable-networks \
    --topology-models ba ws rgg er \
    --timesteps 25000000 \
    --rollout 512 \
    --batch-size 512 \
    --lr 2e-4 \
    --seed 42 \
    --device cuda \
    --offline \
    --entropy-coeff 0.12 \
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
    --plot-dir plots/variable_networks_gnn_F2 \
    --save-json results/F2_ba.json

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
        --plot-dir "plots/variable_networks_gnn_F2_${TOPO}" \
        --save-json "results/F2_${TOPO}.json"
done

echo ""
echo "======================================================================"
echo "Step 4: Plot learning curves (with EMA smoothing alpha=0.3)"
echo "======================================================================"
python3 plot_learning_curves.py \
    --curve "checkpoints/${CKPT_DIR}/learning_curve.csv" \
    --results results/F2_ba.json results/F2_ws.json results/F2_rgg.json results/F2_er.json \
    --labels BA WS RGG ER \
    --run-name F2 \
    --smooth 0.3 \
    --out-dir plots/learning_curves_F2

echo ""
echo "Completed at: $(date)"
echo "Best model: checkpoints/${BEST_REL}"
echo "======================================================================"
