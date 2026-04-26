#!/bin/bash
#SBATCH --job-name=eval_G2
#SBATCH --output=logs/slurm_eval_G2_%j.out
#SBATCH --error=logs/slurm_eval_G2_%j.err
#SBATCH --ntasks=1
#SBATCH --partition=cpu.normal
#SBATCH --mem=16G
#SBATCH --time=4:00:00

set -e
cd ~/DiSNet
eval "$(/itet-stor/$USER/net_scratch/conda/bin/conda shell.bash hook)"
conda activate RL_SL
export WANDB_DIR="/scratch/${USER}/wandb_dir"
cd RL_SL
mkdir -p logs results plots/variable_networks_gnn_G2 plots/variable_networks_gnn_G2_ws plots/variable_networks_gnn_G2_rgg plots/variable_networks_gnn_G2_er plots/connectivity_gnn_G2_ba_m1 plots/connectivity_gnn_G2_ba_m2 plots/connectivity_gnn_G2_ba_m3 plots/connectivity_gnn_G2_ba_m4

BEST_CKPT="checkpoints/variable_networks_gnn_G2/varnet-gnn-G2-20260405-1823_best.pt"

echo "=== Step 1: BA eval (in-distribution) ==="
python3 evaluate.py \
    --variable-networks \
    --model "${BEST_CKPT}" \
    --episodes 100 \
    --device cpu \
    --offline \
    --no-bg-load \
    --plot-dir plots/variable_networks_gnn_G2 \
    --save-json results/G2_ba.json

echo "=== Step 2: WS / RGG / ER eval ==="
for TOPO in ws rgg er; do
    python3 evaluate.py \
        --variable-networks \
        --model "${BEST_CKPT}" \
        --topology-tag test \
        --networks-dir "variable_networks_${TOPO}" \
        --episodes 100 \
        --device cpu \
        --offline \
        --no-bg-load \
        --plot-dir "plots/variable_networks_gnn_G2_${TOPO}" \
        --save-json "results/G2_${TOPO}.json"
done

echo "=== Step 3: Connectivity BA m=2 (in-distribution) ==="
python3 evaluate.py \
    --variable-networks \
    --model "${BEST_CKPT}" \
    --topology-tag test \
    --networks-dir "variable_networks" \
    --episodes 100 \
    --device cpu \
    --offline \
    --no-bg-load \
    --plot-dir "plots/connectivity_gnn_G2_ba_m2" \
    --save-json "results/G2_connectivity_ba_m2.json"

echo "=== Step 4: Connectivity BA m=1,3,4 (OOD) ==="
for M in 1 3 4; do
    NET_DIR="variable_networks_ba_m${M}"
    if [ ! -d "${NET_DIR}" ]; then
        echo "WARNING: ${NET_DIR}/ not found — skipping."
        continue
    fi
    python3 evaluate.py \
        --variable-networks \
        --model "${BEST_CKPT}" \
        --topology-tag test \
        --networks-dir "${NET_DIR}" \
        --episodes 100 \
        --device cpu \
        --offline \
        --no-bg-load \
        --plot-dir "plots/connectivity_gnn_G2_ba_m${M}" \
        --save-json "results/G2_connectivity_ba_m${M}.json"
done

echo "=== Step 5: Learning curves ==="
python3 plot_learning_curves.py \
    --curve "checkpoints/variable_networks_gnn_G2/learning_curve.csv" \
    --results results/G2_ba.json results/G2_ws.json results/G2_rgg.json results/G2_er.json \
    --labels BA WS RGG ER \
    --run-name G2 \
    --smooth 0.3 \
    --out-dir plots/learning_curves_G2

echo "Completed at: $(date)"
echo "Results written to results/G2_*.json"
