#!/bin/bash
#SBATCH --job-name=eval_ensplit_bf
#SBATCH --output=logs/slurm_eval_ensplit_bf_%j.out
#SBATCH --ntasks=1
#SBATCH --nodelist=tikgpu06,tikgpu07,tikgpu09
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --time=47:00:00

# Evaluate EnSplit brute-force (optimal vertical split) alongside SPARL.
# No --ensplit-checkpoint → run_ensplit_on_graph uses _best_vertical_split,
# which exhaustively evaluates all valid contiguous splits in <1 ms.
# DiSNet/MoDNN are skipped for N>=11 (exponential runtime).
# G-E conditions match K14_mod training: moderate fading.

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

# Match K14_mod training G-E conditions
export GE_TRANS_GB=0.15
export GE_TRANS_BG=0.40
export GE_BW_BAD_FACTOR_MIN=0.15
export GE_BW_BAD_FACTOR_MAX=0.25

cd RL_SL
mkdir -p results logs \
    plots/eval_ensplit_bf_rgg \
    plots/eval_ensplit_bf_ba \
    plots/eval_ensplit_bf_ws \
    plots/eval_ensplit_bf_er \
    plots/paper_ensplit_bf

CKPT="checkpoints/variable_networks_SPARL_K14/sparl_best.pt"
NUM_SEQ=10
NUM_STEPS=50
WARMUP=0

echo ""
echo "======================================================================"
echo "Step 1: RGG — in-distribution"
echo "======================================================================"
python3 evaluate_SPARL.py \
    --model               "${CKPT}" \
    --run-id              ensplit_bf \
    --topology-tag        rgg \
    --num-sequences       ${NUM_SEQ} \
    --num-steps           ${NUM_STEPS} \
    --warmup-steps        ${WARMUP} \
    --frozen-warmup       0 \
    --device              cuda \
    --offline \
    --save-json results/ensplit_bf_rgg_dynamic.json \
    --plot-dir  plots/eval_ensplit_bf_rgg

echo ""
echo "======================================================================"
echo "Step 2: BA — OOD topology"
echo "======================================================================"
python3 evaluate_SPARL.py \
    --model               "${CKPT}" \
    --run-id              ensplit_bf \
    --topology-tag        ba \
    --num-sequences       ${NUM_SEQ} \
    --num-steps           ${NUM_STEPS} \
    --warmup-steps        ${WARMUP} \
    --frozen-warmup       0 \
    --device              cuda \
    --offline \
    --save-json results/ensplit_bf_ba_dynamic.json \
    --plot-dir  plots/eval_ensplit_bf_ba

echo ""
echo "======================================================================"
echo "Step 3: WS — OOD topology"
echo "======================================================================"
python3 evaluate_SPARL.py \
    --model               "${CKPT}" \
    --run-id              ensplit_bf \
    --topology-tag        ws \
    --num-sequences       ${NUM_SEQ} \
    --num-steps           ${NUM_STEPS} \
    --warmup-steps        ${WARMUP} \
    --frozen-warmup       0 \
    --device              cuda \
    --offline \
    --save-json results/ensplit_bf_ws_dynamic.json \
    --plot-dir  plots/eval_ensplit_bf_ws

echo ""
echo "======================================================================"
echo "Step 4: ER — OOD topology"
echo "======================================================================"
python3 evaluate_SPARL.py \
    --model               "${CKPT}" \
    --run-id              ensplit_bf \
    --topology-tag        er \
    --num-sequences       ${NUM_SEQ} \
    --num-steps           ${NUM_STEPS} \
    --warmup-steps        ${WARMUP} \
    --frozen-warmup       0 \
    --device              cuda \
    --offline \
    --save-json results/ensplit_bf_er_dynamic.json \
    --plot-dir  plots/eval_ensplit_bf_er

echo ""
echo "======================================================================"
echo "Step 5: Paper plots"
echo "======================================================================"
python3 plot_sparl_paper.py \
    --rgg results/ensplit_bf_rgg_dynamic.json \
    --ba  results/ensplit_bf_ba_dynamic.json  \
    --ws  results/ensplit_bf_ws_dynamic.json  \
    --er  results/ensplit_bf_er_dynamic.json  \
    --out plots/paper_ensplit_bf \
    --lc  checkpoints/variable_networks_SPARL_K14/learning_curve.csv

echo ""
echo "Completed at: $(date)"
echo "======================================================================"
