#!/bin/bash
#SBATCH --job-name=eval_K14_mod_N20
#SBATCH --output=logs/slurm_eval_SPARL_K14_mod_N20_%j.out
#SBATCH --error=/dev/null
#SBATCH --ntasks=1
#SBATCH --nodelist=tikgpu06,tikgpu07
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --time=24:00:00

# Evaluate SPARL-K14 on N=20 only (OOD size), all 4 topology families.
# Baselines attempted with 10s timeout + give-up after 3 consecutive failures.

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

export GE_TRANS_GB=0.15
export GE_TRANS_BG=0.40
export GE_BW_BAD_FACTOR_MIN=0.15
export GE_BW_BAD_FACTOR_MAX=0.25

cd RL_SL
mkdir -p results logs \
    plots/eval_SPARL_K14_mod_N20_rgg \
    plots/eval_SPARL_K14_mod_N20_ba \
    plots/eval_SPARL_K14_mod_N20_ws \
    plots/eval_SPARL_K14_mod_N20_er

CKPT="checkpoints/variable_networks_SPARL_K14/sparl_best.pt"
NUM_SEQ=10
NUM_STEPS=50
WARMUP=0

echo ""
echo "======================================================================"
echo "Step 1: RGG N=20"
echo "======================================================================"
python3 evaluate_SPARL.py \
    --model        "${CKPT}" \
    --run-id       K14_mod_N20 \
    --topology-tag rgg \
    --num-sequences ${NUM_SEQ} \
    --num-steps     ${NUM_STEPS} \
    --warmup-steps  ${WARMUP} \
    --frozen-warmup 0 \
    --device       cuda \
    --offline \
    --no-small \
    --no-ood-size \
    --save-json results/SPARL_K14_mod_N20_rgg_dynamic.json \
    --plot-dir  plots/eval_SPARL_K14_mod_N20_rgg

echo ""
echo "======================================================================"
echo "Step 2: BA N=20"
echo "======================================================================"
python3 evaluate_SPARL.py \
    --model        "${CKPT}" \
    --run-id       K14_mod_N20 \
    --topology-tag ba \
    --num-sequences ${NUM_SEQ} \
    --num-steps     ${NUM_STEPS} \
    --warmup-steps  ${WARMUP} \
    --frozen-warmup 0 \
    --device       cuda \
    --offline \
    --no-small \
    --no-ood-size \
    --save-json results/SPARL_K14_mod_N20_ba_dynamic.json \
    --plot-dir  plots/eval_SPARL_K14_mod_N20_ba

echo ""
echo "======================================================================"
echo "Step 3: WS N=20"
echo "======================================================================"
python3 evaluate_SPARL.py \
    --model        "${CKPT}" \
    --run-id       K14_mod_N20 \
    --topology-tag ws \
    --num-sequences ${NUM_SEQ} \
    --num-steps     ${NUM_STEPS} \
    --warmup-steps  ${WARMUP} \
    --frozen-warmup 0 \
    --device       cuda \
    --offline \
    --no-small \
    --no-ood-size \
    --save-json results/SPARL_K14_mod_N20_ws_dynamic.json \
    --plot-dir  plots/eval_SPARL_K14_mod_N20_ws

echo ""
echo "======================================================================"
echo "Step 4: ER N=20"
echo "======================================================================"
python3 evaluate_SPARL.py \
    --model        "${CKPT}" \
    --run-id       K14_mod_N20 \
    --topology-tag er \
    --num-sequences ${NUM_SEQ} \
    --num-steps     ${NUM_STEPS} \
    --warmup-steps  ${WARMUP} \
    --frozen-warmup 0 \
    --device       cuda \
    --offline \
    --no-small \
    --no-ood-size \
    --save-json results/SPARL_K14_mod_N20_er_dynamic.json \
    --plot-dir  plots/eval_SPARL_K14_mod_N20_er

echo ""
echo "Completed at: $(date)"
echo "======================================================================"
