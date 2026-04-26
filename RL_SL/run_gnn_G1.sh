#!/bin/bash
#SBATCH --job-name=rl_gnn_G1
#SBATCH --output=logs/slurm_gnn_G1_%j.out
#SBATCH --error=logs/slurm_gnn_G1_%j.err
#SBATCH --ntasks=1
#SBATCH --partition=disco.med
#SBATCH --gres=gpu:1
#SBATCH --nodelist=tikgpu07
#SBATCH --mem=32G
#SBATCH --time=47:59:00

# Run G1: E2 config extended to 25M steps.
#   Topologies: BA + WS + RGG + ER  (equal family weight, 2× size weight for n≥7)
#   lr=2e-4  entropy=0.08  clip=0.2  batch=512  25M steps
#   Hypothesis: E2 was the best overall model (2422ms) but stopped at only 15M steps
#               with a non-fixed eval set. Extending to 25M with a fixed eval set tests
#               whether E2 had fully converged or still has room to improve.
#   Changes vs E2: 25M steps (vs 15M), fixed eval set (15 envs/size, 5 reps), EMA plots.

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
mkdir -p logs checkpoints/variable_networks_gnn_G1 results

RUN_TAG="varnet-gnn-G1-$(date +%Y%m%d-%H%M)"
CKPT_DIR="variable_networks_gnn_G1"
BEST_REL="${CKPT_DIR}/${RUN_TAG}_best.pt"
FINAL_REL="${CKPT_DIR}/${RUN_TAG}_final.pt"
LATEST_CKPT="checkpoints/${CKPT_DIR}/ppo_latest.pt"
BEST_CKPT="checkpoints/${CKPT_DIR}/varnet-gnn-G1-20260405-1613_best.pt"

echo "Run tag: ${RUN_TAG}"
if [ -f "${LATEST_CKPT}" ]; then
    echo "Resume checkpoint found: ${LATEST_CKPT}"
    RESUME_FLAG="--resume ${LATEST_CKPT}"
elif [ -f "${BEST_CKPT}" ]; then
    echo "Resuming from best.pt (ppo_latest.pt absent): ${BEST_CKPT}"
    RESUME_FLAG="--resume ${BEST_CKPT} --resume-step 18273280"
else
    echo "No resume checkpoint — starting from scratch."
    RESUME_FLAG=""
fi

echo ""
echo "======================================================================"
echo "Step 1: Train GNN-G1  lr=2e-4  entropy=0.08  clip=0.2  batch=512  25M steps"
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
    --entropy-coeff 0.08 \
    --clip-eps 0.2 \
    --best-model-path "${BEST_REL}" \
    --final-model-path "${FINAL_REL}" \
    --no-bg-load \
    --wandb-project rl-gnn \
    --wandb-run-name "${RUN_TAG}" \
    ${RESUME_FLAG}

echo ""
echo "======================================================================"
echo "Step 2: Evaluate on BA test graphs (in-distribution)"
echo "======================================================================"
python3 evaluate.py \
    --variable-networks \
    --model "checkpoints/${BEST_REL}" \
    --episodes 100 \
    --device cuda \
    --offline \
    --no-bg-load \
    --plot-dir plots/variable_networks_gnn_G1 \
    --save-json results/G1_ba.json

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
        --no-bg-load \
        --plot-dir "plots/variable_networks_gnn_G1_${TOPO}" \
        --save-json "results/G1_${TOPO}.json"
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
    --no-bg-load \
    --plot-dir "plots/connectivity_gnn_G1_ba_m2" \
    --save-json "results/G1_connectivity_ba_m2.json"

echo ""
echo "======================================================================"
echo "Step 5: Connectivity generalisation — BA m=1, 3, 4 (OOD connectivity)"
echo "======================================================================"
for M in 1 3 4; do
    NET_DIR="variable_networks_ba_m${M}"
    if [ ! -d "${NET_DIR}" ]; then
        echo "WARNING: ${NET_DIR}/ not found — run run_generate_connectivity_sets.sh first."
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
        --no-bg-load \
        --plot-dir "plots/connectivity_gnn_G1_ba_m${M}" \
        --save-json "results/G1_connectivity_ba_m${M}.json"
done

echo ""
echo "======================================================================"
echo "Step 6: Plot learning curves (EMA smoothing alpha=0.3)"
echo "======================================================================"
python3 plot_learning_curves.py \
    --curve "checkpoints/${CKPT_DIR}/learning_curve.csv" \
    --results results/G1_ba.json results/G1_ws.json results/G1_rgg.json results/G1_er.json \
    --labels BA WS RGG ER \
    --run-name G1 \
    --smooth 0.3 \
    --out-dir plots/learning_curves_G1

echo ""
echo "Completed at: $(date)"
echo "Best model: checkpoints/${BEST_REL}"
echo "======================================================================"
