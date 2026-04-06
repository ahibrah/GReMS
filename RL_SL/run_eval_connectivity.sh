#!/bin/bash
#SBATCH --job-name=eval_connectivity
#SBATCH --output=logs/slurm_eval_connectivity_%j.out
#SBATCH --error=logs/slurm_eval_connectivity_%j.err
#SBATCH --ntasks=1
#SBATCH --partition=disco.med
#SBATCH --gres=gpu:1
#SBATCH --constraint="geforce_rtx_3090|titan_rtx|tesla_v100"
#SBATCH --mem=8G
#SBATCH --time=04:00:00

# Connectivity-level generalisation evaluation.
# Evaluates the best checkpoint(s) on BA test sets with different m values.
# Run AFTER run_generate_connectivity_sets.sh has created the test graphs.
#
# Usage:
#   sbatch run_eval_connectivity.sh
#
# To override which checkpoints to evaluate, set CKPTS in the environment:
#   CKPTS="checkpoints/variable_networks_gnn_E4/..." sbatch run_eval_connectivity.sh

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
mkdir -p logs results

# ── Checkpoints to evaluate ──
CKPT_F1=$(ls checkpoints/variable_networks_gnn_F1/*_best.pt 2>/dev/null | tail -1)
CKPT_F2=$(ls checkpoints/variable_networks_gnn_F2/*_best.pt 2>/dev/null | tail -1)
CKPT_F3=$(ls checkpoints/variable_networks_gnn_F3/*_best.pt 2>/dev/null | tail -1)
CKPT_F4=$(ls checkpoints/variable_networks_gnn_F4/*_best.pt 2>/dev/null | tail -1)

echo "Checkpoints:"
echo "  F1 (lr=2e-4 ent=0.10 b=512):  ${CKPT_F1:-NOT FOUND}"
echo "  F2 (lr=2e-4 ent=0.12 b=512):  ${CKPT_F2:-NOT FOUND}"
echo "  F3 (lr=1e-4 ent=0.10 b=512):  ${CKPT_F3:-NOT FOUND}"
echo "  F4 (lr=2e-4 ent=0.10 b=1024): ${CKPT_F4:-NOT FOUND}"

EPISODES=100

for MODEL_NAME in F1 F2 F3 F4; do
    eval CKPT=\$CKPT_${MODEL_NAME}
    if [ -z "${CKPT}" ]; then
        echo "WARNING: ${MODEL_NAME} checkpoint not found, skipping."
        continue
    fi

    # ── BA M=2 (in-distribution reference) ──
    echo ""
    echo "======================================================================"
    echo "  ${MODEL_NAME} | BA M=2 (in-distribution reference)"
    echo "======================================================================"
    python3 evaluate.py \
        --variable-networks \
        --model "${CKPT}" \
        --topology-tag test \
        --networks-dir "variable_networks" \
        --episodes ${EPISODES} \
        --device cuda \
        --offline \
        --plot-dir "plots/connectivity_gnn_${MODEL_NAME}_ba_m2" \
        --save-json "results/${MODEL_NAME}_connectivity_ba_m2.json"

    # ── BA M=1, 3, 4 (connectivity generalisation) ──
    for M in 1 3 4; do
        NET_DIR="variable_networks_ba_m${M}"
        if [ ! -d "${NET_DIR}" ]; then
            echo "WARNING: ${NET_DIR}/ not found — run run_generate_connectivity_sets.sh first."
            continue
        fi
        echo ""
        echo "======================================================================"
        echo "  ${MODEL_NAME} | BA M=${M} (connectivity generalisation)"
        echo "======================================================================"
        python3 evaluate.py \
            --variable-networks \
            --model "${CKPT}" \
            --topology-tag test \
            --networks-dir "${NET_DIR}" \
            --episodes ${EPISODES} \
            --device cuda \
            --offline \
            --plot-dir "plots/connectivity_gnn_${MODEL_NAME}_ba_m${M}" \
            --save-json "results/${MODEL_NAME}_connectivity_ba_m${M}.json"
    done
done

echo ""
echo "======================================================================"
echo "All connectivity evaluations completed at: $(date)"
echo "Results saved to results/"
echo "======================================================================"
