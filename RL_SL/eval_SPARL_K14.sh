#!/bin/bash
#SBATCH --job-name=eval_sparl_K14
#SBATCH --output=logs/slurm_eval_SPARL_K14_%j.out
#SBATCH --error=/dev/null
#SBATCH --ntasks=1
#SBATCH --exclude=tikgpu02,tikgpu03
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --time=8:00:00

# Evaluate SPARL-K14 (moderate G-E: GB=0.15, BAD=15-25%, entropy=0.03, no seed).
# Dynamic evaluation: both MMPP and G-E chains advance every step.
# 10 independent trajectories x 50 steps each per network.
# Topologies: RGG (in-dist) + BA, WS, ER (OOD)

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

cd RL_SL
mkdir -p results logs \
    plots/eval_SPARL_K14_rgg \
    plots/eval_SPARL_K14_ba \
    plots/eval_SPARL_K14_ws \
    plots/eval_SPARL_K14_er

CKPT="checkpoints/variable_networks_SPARL_K14/sparl_best.pt"
NUM_SEQ=10
NUM_STEPS=50
WARMUP=0

echo ""
echo "======================================================================"
echo "Step 1: RGG — in-distribution (trained topology)"
echo "======================================================================"
python3 evaluate_SPARL.py \
    --model        "${CKPT}" \
    --run-id       K14 \
    --topology-tag rgg \
    --num-sequences ${NUM_SEQ} \
    --num-steps     ${NUM_STEPS} \
    --warmup-steps  ${WARMUP} \
    --frozen-warmup 0 \
    --device       cpu \
    --offline \
    --save-json results/SPARL_K14_rgg_dynamic.json \
    --plot-dir  plots/eval_SPARL_K14_rgg

echo ""
echo "======================================================================"
echo "Step 2: BA — OOD topology"
echo "======================================================================"
python3 evaluate_SPARL.py \
    --model        "${CKPT}" \
    --run-id       K14 \
    --topology-tag ba \
    --num-sequences ${NUM_SEQ} \
    --num-steps     ${NUM_STEPS} \
    --warmup-steps  ${WARMUP} \
    --frozen-warmup 0 \
    --device       cpu \
    --offline \
    --save-json results/SPARL_K14_ba_dynamic.json \
    --plot-dir  plots/eval_SPARL_K14_ba

echo ""
echo "======================================================================"
echo "Step 3: WS — OOD topology"
echo "======================================================================"
python3 evaluate_SPARL.py \
    --model        "${CKPT}" \
    --run-id       K14 \
    --topology-tag ws \
    --num-sequences ${NUM_SEQ} \
    --num-steps     ${NUM_STEPS} \
    --warmup-steps  ${WARMUP} \
    --frozen-warmup 0 \
    --device       cpu \
    --offline \
    --save-json results/SPARL_K14_ws_dynamic.json \
    --plot-dir  plots/eval_SPARL_K14_ws

echo ""
echo "======================================================================"
echo "Step 4: ER — OOD topology"
echo "======================================================================"
python3 evaluate_SPARL.py \
    --model        "${CKPT}" \
    --run-id       K14 \
    --topology-tag er \
    --num-sequences ${NUM_SEQ} \
    --num-steps     ${NUM_STEPS} \
    --warmup-steps  ${WARMUP} \
    --frozen-warmup 0 \
    --device       cpu \
    --offline \
    --save-json results/SPARL_K14_er_dynamic.json \
    --plot-dir  plots/eval_SPARL_K14_er

echo ""
echo "Completed at: $(date)"
echo "======================================================================"
