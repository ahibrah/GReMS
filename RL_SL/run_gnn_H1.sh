#!/bin/bash
#SBATCH --job-name=rl_gnn_H1
#SBATCH --output=logs/slurm_gnn_H1_%j.out
#SBATCH --error=logs/slurm_gnn_H1_%j.err
#SBATCH --ntasks=1
#SBATCH --partition=disco.med
#SBATCH --gres=gpu:1
#SBATCH --nodelist=tikgpu07
#SBATCH --mem=32G
#SBATCH --time=47:59:00

# Run H1: G1 config + MMPP background compute load (Phase 1).
#   Topologies: BA + WS + RGG + ER  (equal family weight, 2× size weight for n≥7)
#   lr=2e-4  entropy=0.08  clip=0.2  batch=512  25M steps
#   MMPP: LOW=U(0.10,0.35)  HIGH=U(0.55,0.80)  ν_lh=0.05  ν_hl=0.20
#          P(HIGH)≈0.20,  E[ρ]≈0.315,  COMPUTE_SLOWDOWN_MAX=4.0
#
#   Hypothesis: G1 was the best overall model (lowest mean latency across BA/WS/RGG/ER).
#   H1 extends G1 to include realistic exogenous background load so the agent
#   learns to route inference away from heavily-loaded nodes.  The M/M/1 slowdown
#   (×1.11 at ρ=0.1 up to ×4.0 cap) directly enters the reward signal, incentivising
#   load-aware placement.  We expect higher absolute latencies but a policy that
#   generalises better under real device conditions.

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
mkdir -p logs checkpoints/variable_networks_gnn_H1 results

RUN_TAG="varnet-gnn-H1-$(date +%Y%m%d-%H%M)"
CKPT_DIR="variable_networks_gnn_H1"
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
echo "Step 1: Train GNN-H1  lr=2e-4  entropy=0.08  clip=0.2  batch=512  25M steps"
echo "         Mixed topology: BA + WS + RGG + ER   MMPP background load ON"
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
echo "Step 2: Evaluate on BA test graphs (in-distribution)"
echo "======================================================================"
python3 evaluate.py \
    --variable-networks \
    --model "checkpoints/${BEST_REL}" \
    --episodes 100 \
    --device cuda \
    --offline \
    --plot-dir plots/variable_networks_gnn_H1 \
    --save-json results/H1_ba.json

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
        --plot-dir "plots/variable_networks_gnn_H1_${TOPO}" \
        --save-json "results/H1_${TOPO}.json"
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
    --plot-dir "plots/connectivity_gnn_H1_ba_m2" \
    --save-json "results/H1_connectivity_ba_m2.json"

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
        --plot-dir "plots/connectivity_gnn_H1_ba_m${M}" \
        --save-json "results/H1_connectivity_ba_m${M}.json"
done

echo ""
echo "======================================================================"
echo "Step 6: Plot learning curves (EMA smoothing alpha=0.3)"
echo "======================================================================"
python3 plot_learning_curves.py \
    --curve "checkpoints/${CKPT_DIR}/learning_curve.csv" \
    --results results/H1_ba.json results/H1_ws.json results/H1_rgg.json results/H1_er.json \
    --labels BA WS RGG ER \
    --run-name H1 \
    --smooth 0.3 \
    --out-dir plots/learning_curves_H1

echo ""
echo "Completed at: $(date)"
echo "Best model: checkpoints/${BEST_REL}"
echo "======================================================================"
