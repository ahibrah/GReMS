#!/bin/bash
#SBATCH --job-name=eval_K11_aggr
#SBATCH --output=logs/slurm_eval_SPARL_K11_aggr_%j.out
#SBATCH --error=/dev/null
#SBATCH --ntasks=1
#SBATCH --exclude=tikgpu02,tikgpu03
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --time=8:00:00

# Evaluate SPARL-K11 under its own training G-E conditions (aggressive):
#   GE_TRANS_GB=0.20, GE_TRANS_BG=0.40, BAD BW=5-15%
# Steady-state P(BAD) = 33% with near-zero BW in bad state.
# Compare with eval_SPARL_K11.sh (default G-E) to isolate train-eval match.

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

# Aggressive G-E — match K11 training conditions
export GE_TRANS_GB=0.20
export GE_TRANS_BG=0.40
export GE_BW_BAD_FACTOR_MIN=0.05
export GE_BW_BAD_FACTOR_MAX=0.15

cd RL_SL
mkdir -p results logs \
    plots/eval_SPARL_K11_aggr_rgg \
    plots/eval_SPARL_K11_aggr_ba \
    plots/eval_SPARL_K11_aggr_ws \
    plots/eval_SPARL_K11_aggr_er

CKPT="checkpoints/variable_networks_SPARL_K11/sparl_best.pt"
NUM_SEQ=10
NUM_STEPS=50
WARMUP=0

echo ""
echo "======================================================================"
echo "Step 1: RGG — in-distribution (trained topology)"
echo "======================================================================"
python3 evaluate_SPARL.py \
    --model        "${CKPT}" \
    --run-id       K11_aggr \
    --topology-tag rgg \
    --num-sequences ${NUM_SEQ} \
    --num-steps     ${NUM_STEPS} \
    --warmup-steps  ${WARMUP} \
    --frozen-warmup 0 \
    --device       cpu \
    --offline \
    --save-json results/SPARL_K11_aggr_rgg_dynamic.json \
    --plot-dir  plots/eval_SPARL_K11_aggr_rgg

echo ""
echo "======================================================================"
echo "Step 2: BA — OOD topology"
echo "======================================================================"
python3 evaluate_SPARL.py \
    --model        "${CKPT}" \
    --run-id       K11_aggr \
    --topology-tag ba \
    --num-sequences ${NUM_SEQ} \
    --num-steps     ${NUM_STEPS} \
    --warmup-steps  ${WARMUP} \
    --frozen-warmup 0 \
    --device       cpu \
    --offline \
    --save-json results/SPARL_K11_aggr_ba_dynamic.json \
    --plot-dir  plots/eval_SPARL_K11_aggr_ba

echo ""
echo "======================================================================"
echo "Step 3: WS — OOD topology"
echo "======================================================================"
python3 evaluate_SPARL.py \
    --model        "${CKPT}" \
    --run-id       K11_aggr \
    --topology-tag ws \
    --num-sequences ${NUM_SEQ} \
    --num-steps     ${NUM_STEPS} \
    --warmup-steps  ${WARMUP} \
    --frozen-warmup 0 \
    --device       cpu \
    --offline \
    --save-json results/SPARL_K11_aggr_ws_dynamic.json \
    --plot-dir  plots/eval_SPARL_K11_aggr_ws

echo ""
echo "======================================================================"
echo "Step 4: ER — OOD topology"
echo "======================================================================"
python3 evaluate_SPARL.py \
    --model        "${CKPT}" \
    --run-id       K11_aggr \
    --topology-tag er \
    --num-sequences ${NUM_SEQ} \
    --num-steps     ${NUM_STEPS} \
    --warmup-steps  ${WARMUP} \
    --frozen-warmup 0 \
    --device       cpu \
    --offline \
    --save-json results/SPARL_K11_aggr_er_dynamic.json \
    --plot-dir  plots/eval_SPARL_K11_aggr_er

echo ""
echo "Completed at: $(date)"
echo "======================================================================"
