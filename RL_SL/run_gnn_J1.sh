#!/bin/bash
#SBATCH --job-name=rl_gnn_J1
#SBATCH --output=logs/slurm_gnn_J1_%j.out
#SBATCH --error=logs/slurm_gnn_J1_%j.err
#SBATCH --ntasks=1
#SBATCH --partition=disco.med
#SBATCH --nodelist=tikgpu09
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --time=47:59:00

# Run J1: Fresh training — targeted fix for large-graph failures.
#   Root cause: large graphs (n=6-10) fail across all topologies despite 2× sampling
#   weight for n≥7. The problem is NOT exposure — it is gradient noise: MMPP creates
#   many independent load interactions across more nodes, making each large-graph
#   rollout too noisy for PPO to reliably learn from in 4 epochs.
#
#   Changes vs I3:
#     - ppo-epochs: 4 → 8   (more gradient steps per noisy large-graph rollout)
#     - rollout:  512 → 1024 (collect more samples before update to average out MMPP noise)
#     - large-graph-size: 7 → 6  (n≥6 gets 2× weight; n=6 RGG -55% currently unseen boost)
#     - entropy-coeff: 0.05 → 0.04  (slightly sharper policy; proven better trend I1→I3)
#     - batch: 512  (keep I3's value — I2's batch=1024 degraded after step 4M)
#   All other settings identical to I3 (lr=2e-4, clip=0.2, obs=598, MMPP ON).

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
mkdir -p logs checkpoints/variable_networks_gnn_J1 results \
    plots/variable_networks_gnn_J1 \
    plots/variable_networks_gnn_J1_ws \
    plots/variable_networks_gnn_J1_rgg \
    plots/variable_networks_gnn_J1_er \
    plots/connectivity_gnn_J1_ba_m1 \
    plots/connectivity_gnn_J1_ba_m2 \
    plots/connectivity_gnn_J1_ba_m3 \
    plots/connectivity_gnn_J1_ba_m4 \
    plots/learning_curves_J1

RUN_TAG="varnet-gnn-J1-$(date +%Y%m%d-%H%M)"
CKPT_DIR="variable_networks_gnn_J1"
BEST_REL="${CKPT_DIR}/${RUN_TAG}_best.pt"
FINAL_REL="${CKPT_DIR}/${RUN_TAG}_final.pt"

echo "Run tag: ${RUN_TAG}"

echo ""
echo "======================================================================"
echo "Step 1: Train GNN-J1  lr=2e-4  entropy=0.04  clip=0.2  batch=512  35M steps"
echo "         obs=598 dims  Mixed topology: BA+WS+RGG+ER  MMPP ON"
echo "         ppo-epochs=8  rollout=1024  large-graph-size=6"
echo "======================================================================"
python3 train.py \
    --variable-networks \
    --topology-models ba ws rgg er \
    --timesteps 35000000 \
    --rollout 1024 \
    --batch-size 512 \
    --lr 2e-4 \
    --seed 42 \
    --device cuda \
    --offline \
    --entropy-coeff 0.04 \
    --clip-eps 0.2 \
    --ppo-epochs 8 \
    --large-graph-size 6 \
    --best-model-path "${BEST_REL}" \
    --final-model-path "${FINAL_REL}" \
    --wandb-project rl-gnn \
    --wandb-run-name "${RUN_TAG}"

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
    --plot-dir plots/variable_networks_gnn_J1 \
    --save-json results/J1_ba.json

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
        --plot-dir "plots/variable_networks_gnn_J1_${TOPO}" \
        --save-json "results/J1_${TOPO}.json"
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
    --plot-dir "plots/connectivity_gnn_J1_ba_m2" \
    --save-json "results/J1_connectivity_ba_m2.json"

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
        --plot-dir "plots/connectivity_gnn_J1_ba_m${M}" \
        --save-json "results/J1_connectivity_ba_m${M}.json"
done

echo ""
echo "======================================================================"
echo "Step 6: Plot learning curves"
echo "======================================================================"
python3 plot_learning_curves.py \
    --curve "checkpoints/${CKPT_DIR}/learning_curve.csv" \
    --results results/J1_ba.json results/J1_ws.json results/J1_rgg.json results/J1_er.json \
    --labels BA WS RGG ER \
    --run-name J1 \
    --smooth 0.3 \
    --out-dir plots/learning_curves_J1

echo ""
echo "Completed at: $(date)"
echo "Best model: checkpoints/${BEST_REL}"
echo "======================================================================"
