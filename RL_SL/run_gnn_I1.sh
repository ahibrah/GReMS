#!/bin/bash
#SBATCH --job-name=rl_gnn_I1
#SBATCH --output=logs/slurm_gnn_I1_%j.out
#SBATCH --error=logs/slurm_gnn_I1_%j.err
#SBATCH --ntasks=1
#SBATCH --partition=disco.med
#SBATCH --nodelist=tikgpu06
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --time=47:59:00

# Run I1: H1 config + improved observations (598 dims vs 553).
#   Changes vs H1:
#     - Block 1 (node stats): added effective_capacity = compute_capacity*(1-load)
#       → 4×4=16 dims (was 12).  Gives critic a direct load-conditioned signal.
#     - Block 6 (per-node):   added effective_capacity_norm as 4th per-node feat
#       → MAX_NODES×4=80 dims (was 60).  GNN can directly route away from loaded nodes.
#     - Block 9 (layer costs): added cumulative_flops_fraction alongside activation_size
#       → 21×2=42 dims (was 21).  Guides proportional chunk allocation to bottleneck groups.
#   Total obs: 598 dims (was 553).
#   All other settings identical to H1 (lr=2e-4, entropy=0.08, clip=0.2, MMPP ON).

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
mkdir -p logs checkpoints/variable_networks_gnn_I1 results \
    plots/variable_networks_gnn_I1 \
    plots/variable_networks_gnn_I1_ws \
    plots/variable_networks_gnn_I1_rgg \
    plots/variable_networks_gnn_I1_er \
    plots/connectivity_gnn_I1_ba_m1 \
    plots/connectivity_gnn_I1_ba_m2 \
    plots/connectivity_gnn_I1_ba_m3 \
    plots/connectivity_gnn_I1_ba_m4 \
    plots/learning_curves_I1

RUN_TAG="varnet-gnn-I1-$(date +%Y%m%d-%H%M)"
CKPT_DIR="variable_networks_gnn_I1"
BEST_REL="${CKPT_DIR}/${RUN_TAG}_best.pt"
FINAL_REL="${CKPT_DIR}/${RUN_TAG}_final.pt"
LATEST_CKPT="checkpoints/${CKPT_DIR}/ppo_latest.pt"

echo "Run tag: ${RUN_TAG}"
# NOTE: I1 has a different obs dim (598) than H1 (553) — cannot resume from H1.
# Only resume if a previous I1 latest checkpoint exists.
if [ -f "${LATEST_CKPT}" ]; then
    echo "Resume checkpoint found: ${LATEST_CKPT}"
    RESUME_FLAG="--resume ${LATEST_CKPT}"
else
    echo "No resume checkpoint — starting from scratch."
    RESUME_FLAG=""
fi

echo ""
echo "======================================================================"
echo "Step 1: Train GNN-I1  lr=2e-4  entropy=0.08  clip=0.2  batch=512  25M steps"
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
    --entropy-coeff 0.08 \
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
    --plot-dir plots/variable_networks_gnn_I1 \
    --save-json results/I1_ba.json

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
        --plot-dir "plots/variable_networks_gnn_I1_${TOPO}" \
        --save-json "results/I1_${TOPO}.json"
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
    --plot-dir "plots/connectivity_gnn_I1_ba_m2" \
    --save-json "results/I1_connectivity_ba_m2.json"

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
        --plot-dir "plots/connectivity_gnn_I1_ba_m${M}" \
        --save-json "results/I1_connectivity_ba_m${M}.json"
done

echo ""
echo "======================================================================"
echo "Step 6: Plot learning curves"
echo "======================================================================"
python3 plot_learning_curves.py \
    --curve "checkpoints/${CKPT_DIR}/learning_curve.csv" \
    --results results/I1_ba.json results/I1_ws.json results/I1_rgg.json results/I1_er.json \
    --labels BA WS RGG ER \
    --run-name I1 \
    --smooth 0.3 \
    --out-dir plots/learning_curves_I1

echo ""
echo "Completed at: $(date)"
echo "Best model: checkpoints/${BEST_REL}"
echo "======================================================================"
