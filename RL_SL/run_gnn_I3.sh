#!/bin/bash
#SBATCH --job-name=rl_gnn_I3
#SBATCH --output=logs/slurm_gnn_I3_%j.out
#SBATCH --error=logs/slurm_gnn_I3_%j.err
#SBATCH --ntasks=1
#SBATCH --partition=disco.med
#SBATCH --nodelist=tikgpu06
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --time=47:59:00

# Run I3: Lower entropy — less randomness, more exploitation.
#   Changes vs I1:
#     - lr: 2e-4  (same as I1)
#     - entropy-coeff: 0.08 → 0.05  (less exploration)
#     - clip-eps: 0.2  (same as I1)
#   All other settings identical to I1 (obs=598, MMPP ON).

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
mkdir -p logs checkpoints/variable_networks_gnn_I3 results \
    plots/variable_networks_gnn_I3 \
    plots/variable_networks_gnn_I3_ws \
    plots/variable_networks_gnn_I3_rgg \
    plots/variable_networks_gnn_I3_er \
    plots/connectivity_gnn_I3_ba_m1 \
    plots/connectivity_gnn_I3_ba_m2 \
    plots/connectivity_gnn_I3_ba_m3 \
    plots/connectivity_gnn_I3_ba_m4 \
    plots/learning_curves_I3

RUN_TAG="varnet-gnn-I3-$(date +%Y%m%d-%H%M)"
CKPT_DIR="variable_networks_gnn_I3"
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
echo "Step 1: Train GNN-I3  lr=2e-4  entropy=0.05  clip=0.2  batch=512  25M steps"
echo "         obs=598 dims  Mixed topology: BA+WS+RGG+ER  MMPP load ON"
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
    --entropy-coeff 0.05 \
    --clip-eps 0.2 \
    --best-model-path "${BEST_REL}" \
    --final-model-path "${FINAL_REL}" \
    --wandb-project rl-gnn \
    --wandb-run-name "${RUN_TAG}" \
    ${RESUME_FLAG}

echo ""
echo "======================================================================"
echo "Step 2: Evaluate on BA test graphs (in-distribution, best-of-10)"
echo "======================================================================"
python3 evaluate.py \
    --variable-networks \
    --model "checkpoints/${BEST_REL}" \
    --episodes 100 \
    --device cuda \
    --offline \
    --best-of-k 10 \
    --plot-dir plots/variable_networks_gnn_I3 \
    --save-json results/I3_ba.json

echo ""
echo "======================================================================"
echo "Step 3: Evaluate on WS / RGG / ER test graphs (best-of-10)"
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
        --best-of-k 10 \
        --plot-dir "plots/variable_networks_gnn_I3_${TOPO}" \
        --save-json "results/I3_${TOPO}.json"
done

echo ""
echo "======================================================================"
echo "Step 4: Connectivity generalisation — BA m=2 (in-distribution reference)"
echo "======================================================================"
python3 evaluate.py \
    --variable-networks \
    --model "checkpoints/${BEST_REL}" \
    --topology-tag test \
    --networks-dir "variable_networks" \
    --episodes 100 \
    --device cuda \
    --offline \
    --best-of-k 10 \
    --plot-dir "plots/connectivity_gnn_I3_ba_m2" \
    --save-json "results/I3_connectivity_ba_m2.json"

echo ""
echo "======================================================================"
echo "Step 5: Connectivity generalisation — BA m=1, 3, 4 (OOD connectivity)"
echo "======================================================================"
for M in 1 3 4; do
    NET_DIR="variable_networks_ba_m${M}"
    if [ ! -d "${NET_DIR}" ]; then
        echo "WARNING: ${NET_DIR}/ not found — skipping."
        continue
    fi
    python3 evaluate.py \
        --variable-networks \
        --model "checkpoints/${BEST_REL}" \
        --topology-tag test \
        --networks-dir "${NET_DIR}" \
        --episodes 100 \
        --device cuda \
        --offline \
        --best-of-k 10 \
        --plot-dir "plots/connectivity_gnn_I3_ba_m${M}" \
        --save-json "results/I3_connectivity_ba_m${M}.json"
done

echo ""
echo "======================================================================"
echo "Step 6: Plot learning curves"
echo "======================================================================"
python3 plot_learning_curves.py \
    --curve "checkpoints/${CKPT_DIR}/learning_curve.csv" \
    --results results/I3_ba.json results/I3_ws.json results/I3_rgg.json results/I3_er.json \
    --labels BA WS RGG ER \
    --run-name I3 \
    --smooth 0.3 \
    --out-dir plots/learning_curves_I3

echo ""
echo "Completed at: $(date)"
echo "Best model: checkpoints/${BEST_REL}"
echo "======================================================================"
