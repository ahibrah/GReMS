#!/bin/bash
#SBATCH --job-name=eval_G1
#SBATCH --output=logs/slurm_eval_G1_%j.out
#SBATCH --error=logs/slurm_eval_G1_%j.err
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
mkdir -p logs results plots/variable_networks_gnn_G1 plots/variable_networks_gnn_G1_ws plots/variable_networks_gnn_G1_rgg plots/variable_networks_gnn_G1_er plots/connectivity_gnn_G1_ba_m1 plots/connectivity_gnn_G1_ba_m2 plots/connectivity_gnn_G1_ba_m3 plots/connectivity_gnn_G1_ba_m4

BEST_CKPT="checkpoints/variable_networks_gnn_G1/varnet-gnn-G1-20260405-1613_best.pt"

echo "=== Step 1: BA eval (in-distribution) ==="
python3 evaluate.py \
    --variable-networks \
    --model "${BEST_CKPT}" \
    --episodes 100 \
    --device cpu \
    --offline \
    --no-bg-load \
    --plot-dir plots/variable_networks_gnn_G1 \
    --save-json results/G1_ba.json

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
        --plot-dir "plots/variable_networks_gnn_G1_${TOPO}" \
        --save-json "results/G1_${TOPO}.json"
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
    --plot-dir "plots/connectivity_gnn_G1_ba_m2" \
    --save-json "results/G1_connectivity_ba_m2.json"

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
        --plot-dir "plots/connectivity_gnn_G1_ba_m${M}" \
        --save-json "results/G1_connectivity_ba_m${M}.json"
done

echo "=== Step 5: Regenerate learning curves with corrected eval results ==="
python3 plot_learning_curves.py \
    --curve "checkpoints/variable_networks_gnn_G1/learning_curve.csv" \
    --results results/G1_ba.json results/G1_ws.json results/G1_rgg.json results/G1_er.json \
    --labels BA WS RGG ER \
    --run-name G1 \
    --smooth 0.3 \
    --out-dir plots/learning_curves_G1

echo "Completed at: $(date)"
echo "Results written to results/G1_*.json"
