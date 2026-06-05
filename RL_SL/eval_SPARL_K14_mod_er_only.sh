#!/bin/bash
#SBATCH --job-name=eval_K14_er
#SBATCH --output=logs/slurm_eval_SPARL_K14_mod_er_%j.out
#SBATCH --error=logs/slurm_eval_SPARL_K14_mod_er_%j.out
#SBATCH --ntasks=1
#SBATCH --nodelist=tikgpu06,tikgpu07,tikgpu09
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --time=47:00:00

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
mkdir -p results logs plots/eval_SPARL_K14_mod_er plots/paper_K14_mod

CKPT="checkpoints/variable_networks_SPARL_K14/sparl_best.pt"
ENSPLIT_CKPT="checkpoints/ensplit/ensplit_best.pt"

echo ""
echo "======================================================================"
echo "ER — OOD topology"
echo "======================================================================"
python3 evaluate_SPARL.py \
    --model               "${CKPT}" \
    --run-id              K14_mod \
    --topology-tag        er \
    --num-sequences       10 \
    --num-steps           50 \
    --warmup-steps        0 \
    --frozen-warmup       0 \
    --device              cuda \
    --offline \
    --ensplit-checkpoint  "${ENSPLIT_CKPT}" \
    --save-json results/SPARL_K14_mod_er_dynamic.json \
    --plot-dir  plots/eval_SPARL_K14_mod_er

echo ""
echo "======================================================================"
echo "Paper plots — aggregated across all topologies"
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
