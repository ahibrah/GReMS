#!/bin/bash
#SBATCH --job-name=eval_K14_mod
#SBATCH --output=logs/slurm_eval_SPARL_K14_mod_%j.out
#SBATCH --ntasks=1
#SBATCH --nodelist=tikgpu06,tikgpu07,tikgpu09
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --time=8:00:00

# Evaluate SPARL-K13 under its own training G-E conditions (moderate):
#   GE_TRANS_GB=0.15, GE_TRANS_BG=0.40, BAD BW=15-25%
# Steady-state P(BAD) = 27% with moderate BW degradation in bad state.
# Compare with eval_SPARL_K14.sh (default G-E) to isolate train-eval match.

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
export GE_TRANS_GB=0.15
export GE_TRANS_BG=0.40
export GE_BW_BAD_FACTOR_MIN=0.15
export GE_BW_BAD_FACTOR_MAX=0.25

cd RL_SL
mkdir -p results logs \
    plots/eval_SPARL_K14_mod_rgg \
    plots/eval_SPARL_K14_mod_ba \
    plots/eval_SPARL_K14_mod_ws \
    plots/eval_SPARL_K14_mod_er \
    plots/paper_K14_mod

CKPT="checkpoints/variable_networks_SPARL_K14/sparl_best.pt"
ENSPLIT_CKPT="checkpoints/ensplit/ensplit_best.pt"
NUM_SEQ=10
NUM_STEPS=50
WARMUP=0

echo ""
echo "======================================================================"
echo "Step 1: RGG — in-distribution (trained topology)"
echo "======================================================================"
python3 evaluate_SPARL.py \
    --model               "${CKPT}" \
    --run-id              K14_mod \
    --topology-tag        rgg \
    --num-sequences       ${NUM_SEQ} \
    --num-steps           ${NUM_STEPS} \
    --warmup-steps        ${WARMUP} \
    --frozen-warmup       0 \
    --device              cuda \
    --offline \
    --ensplit-checkpoint  "${ENSPLIT_CKPT}" \
    --save-json results/SPARL_K14_mod_rgg_dynamic.json \
    --plot-dir  plots/eval_SPARL_K14_mod_rgg

echo ""
echo "======================================================================"
echo "Step 2: BA — OOD topology"
echo "======================================================================"
python3 evaluate_SPARL.py \
    --model               "${CKPT}" \
    --run-id              K14_mod \
    --topology-tag        ba \
    --num-sequences       ${NUM_SEQ} \
    --num-steps           ${NUM_STEPS} \
    --warmup-steps        ${WARMUP} \
    --frozen-warmup       0 \
    --device              cuda \
    --offline \
    --ensplit-checkpoint  "${ENSPLIT_CKPT}" \
    --save-json results/SPARL_K14_mod_ba_dynamic.json \
    --plot-dir  plots/eval_SPARL_K14_mod_ba

echo ""
echo "======================================================================"
echo "Step 3: WS — OOD topology"
echo "======================================================================"
python3 evaluate_SPARL.py \
    --model               "${CKPT}" \
    --run-id              K14_mod \
    --topology-tag        ws \
    --num-sequences       ${NUM_SEQ} \
    --num-steps           ${NUM_STEPS} \
    --warmup-steps        ${WARMUP} \
    --frozen-warmup       0 \
    --device              cuda \
    --offline \
    --ensplit-checkpoint  "${ENSPLIT_CKPT}" \
    --save-json results/SPARL_K14_mod_ws_dynamic.json \
    --plot-dir  plots/eval_SPARL_K14_mod_ws

echo ""
echo "======================================================================"
echo "Step 4: ER — OOD topology"
echo "======================================================================"
python3 evaluate_SPARL.py \
    --model               "${CKPT}" \
    --run-id              K14_mod \
    --topology-tag        er \
    --num-sequences       ${NUM_SEQ} \
    --num-steps           ${NUM_STEPS} \
    --warmup-steps        ${WARMUP} \
    --frozen-warmup       0 \
    --device              cuda \
    --offline \
    --ensplit-checkpoint  "${ENSPLIT_CKPT}" \
    --save-json results/SPARL_K14_mod_er_dynamic.json \
    --plot-dir  plots/eval_SPARL_K14_mod_er

echo ""
echo "======================================================================"
echo "Step 5: Paper plots — aggregated across all topologies"
echo "======================================================================"
python3 plot_sparl_paper.py \
    --rgg results/SPARL_K14_mod_rgg_dynamic.json \
    --ba  results/SPARL_K14_mod_ba_dynamic.json  \
    --ws  results/SPARL_K14_mod_ws_dynamic.json  \
    --er  results/SPARL_K14_mod_er_dynamic.json  \
    --out plots/paper_K14_mod \
    --lc  checkpoints/variable_networks_SPARL_K14/learning_curve.csv

echo ""
echo "Completed at: $(date)"
echo "======================================================================"
