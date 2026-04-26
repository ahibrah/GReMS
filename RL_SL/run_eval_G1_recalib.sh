#!/bin/bash
#SBATCH --job-name=eval_G1_recalib
#SBATCH --output=logs/slurm_eval_G1_recalib_%j.out
#SBATCH --error=logs/slurm_eval_G1_recalib_%j.err
#SBATCH --ntasks=1
#SBATCH --partition=cpu.normal
#SBATCH --mem=16G
#SBATCH --time=4:00:00

# Evaluation with recalibrated LAYER_FWD_MS (ETH tik42x, Xeon E5-2690, 394ms total).
# Results stored under results/recalib/ and plots/recalib/ to keep them
# separate from the original 896ms-calibration results.

set -e
cd ~/DiSNet
eval "$(/itet-stor/$USER/net_scratch/conda/bin/conda shell.bash hook)"
conda activate RL_SL
cd RL_SL

mkdir -p logs \
    results/recalib \
    plots/recalib/variable_networks_gnn_G1 \
    plots/recalib/variable_networks_gnn_G1_ws \
    plots/recalib/variable_networks_gnn_G1_rgg \
    plots/recalib/variable_networks_gnn_G1_er \
    plots/recalib/connectivity_gnn_G1_ba_m1 \
    plots/recalib/connectivity_gnn_G1_ba_m2 \
    plots/recalib/connectivity_gnn_G1_ba_m3 \
    plots/recalib/connectivity_gnn_G1_ba_m4 \
    plots/recalib/learning_curves_G1

BEST_CKPT="checkpoints/variable_networks_gnn_G1/varnet-gnn-G1-20260405-1613_best.pt"

echo "=== Step 1: BA eval (in-distribution) ==="
python3 evaluate.py \
    --variable-networks \
    --model "${BEST_CKPT}" \
    --episodes 100 \
    --device cpu \
    --offline \
    --no-bg-load \
    --plot-dir plots/recalib/variable_networks_gnn_G1 \
    --save-json results/recalib/G1_ba.json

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
        --plot-dir "plots/recalib/variable_networks_gnn_G1_${TOPO}" \
        --save-json "results/recalib/G1_${TOPO}.json"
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
    --plot-dir "plots/recalib/connectivity_gnn_G1_ba_m2" \
    --save-json "results/recalib/G1_connectivity_ba_m2.json"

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
        --plot-dir "plots/recalib/connectivity_gnn_G1_ba_m${M}" \
        --save-json "results/recalib/G1_connectivity_ba_m${M}.json"
done

echo "=== Step 5: Learning curves ==="
python3 plot_learning_curves.py \
    --curve "checkpoints/variable_networks_gnn_G1/learning_curve.csv" \
    --results results/recalib/G1_ba.json results/recalib/G1_ws.json results/recalib/G1_rgg.json results/recalib/G1_er.json \
    --labels BA WS RGG ER \
    --run-name G1 \
    --smooth 0.3 \
    --out-dir plots/recalib/learning_curves_G1

echo "Completed at: $(date)"
echo "Results written to results/recalib/G1_*.json"
