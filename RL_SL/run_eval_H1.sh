#!/bin/bash
#SBATCH --job-name=eval_H1_k10
#SBATCH --output=logs/slurm_eval_H1_%j.out
#SBATCH --error=logs/slurm_eval_H1_%j.err
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --partition=disco.med
#SBATCH --nodelist=tikgpu[04-07,09]
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --time=1:00:00

set -e
cd ~/DiSNet
eval "$(/itet-stor/$USER/net_scratch/conda/bin/conda shell.bash hook)"
conda activate RL_SL
export WANDB_DIR="/scratch/${USER}/wandb_dir"
cd RL_SL
mkdir -p logs results \
    plots/variable_networks_gnn_H1 \
    plots/variable_networks_gnn_H1_ws \
    plots/variable_networks_gnn_H1_rgg \
    plots/variable_networks_gnn_H1_er \
    plots/connectivity_gnn_H1_ba_m1 \
    plots/connectivity_gnn_H1_ba_m2 \
    plots/connectivity_gnn_H1_ba_m3 \
    plots/connectivity_gnn_H1_ba_m4

BEST_CKPT="checkpoints/variable_networks_gnn_H1/varnet-gnn-H1-20260406-1330_best.pt"

echo "=== Running BA / WS / RGG / ER in parallel ==="

python3 evaluate.py \
    --variable-networks \
    --model "${BEST_CKPT}" \
    --episodes 100 \
    --device cuda \
    --offline \
    --best-of-k 10 \
    --plot-dir plots/variable_networks_gnn_H1 \
    --save-json results/H1_ba.json &
PID_BA=$!

python3 evaluate.py \
    --variable-networks \
    --model "${BEST_CKPT}" \
    --topology-tag test \
    --networks-dir "variable_networks_ws" \
    --episodes 100 \
    --device cuda \
    --offline \
    --best-of-k 10 \
    --plot-dir plots/variable_networks_gnn_H1_ws \
    --save-json results/H1_ws.json &
PID_WS=$!

python3 evaluate.py \
    --variable-networks \
    --model "${BEST_CKPT}" \
    --topology-tag test \
    --networks-dir "variable_networks_rgg" \
    --episodes 100 \
    --device cuda \
    --offline \
    --best-of-k 10 \
    --plot-dir plots/variable_networks_gnn_H1_rgg \
    --save-json results/H1_rgg.json &
PID_RGG=$!

python3 evaluate.py \
    --variable-networks \
    --model "${BEST_CKPT}" \
    --topology-tag test \
    --networks-dir "variable_networks_er" \
    --episodes 100 \
    --device cuda \
    --offline \
    --best-of-k 10 \
    --plot-dir plots/variable_networks_gnn_H1_er \
    --save-json results/H1_er.json &
PID_ER=$!

echo "Waiting for BA / WS / RGG / ER ..."
wait $PID_BA && echo "BA done" || { echo "BA FAILED"; exit 1; }
wait $PID_WS && echo "WS done" || { echo "WS FAILED"; exit 1; }
wait $PID_RGG && echo "RGG done" || { echo "RGG FAILED"; exit 1; }
wait $PID_ER && echo "ER done" || { echo "ER FAILED"; exit 1; }

echo "=== Step 3: Connectivity BA m=2 (in-distribution) ==="
python3 evaluate.py \
    --variable-networks \
    --model "${BEST_CKPT}" \
    --topology-tag test \
    --networks-dir "variable_networks" \
    --episodes 100 \
    --device cuda \
    --offline \
    --best-of-k 10 \
    --plot-dir "plots/connectivity_gnn_H1_ba_m2" \
    --save-json "results/H1_connectivity_ba_m2.json" &
PID_M2=$!

echo "=== Step 4: Connectivity BA m=1,3,4 (OOD) in parallel ==="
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
        --device cuda \
        --offline \
        --best-of-k 10 \
        --plot-dir "plots/connectivity_gnn_H1_ba_m${M}" \
        --save-json "results/H1_connectivity_ba_m${M}.json" &
done

wait
echo "All connectivity evals done"

echo "=== Step 5: Learning curves ==="
python3 plot_learning_curves.py \
    --curve "checkpoints/variable_networks_gnn_H1/learning_curve.csv" \
    --results results/H1_ba.json results/H1_ws.json results/H1_rgg.json results/H1_er.json \
    --labels BA WS RGG ER \
    --run-name H1 \
    --smooth 0.3 \
    --out-dir plots/learning_curves_H1

echo "Completed at: $(date)"
echo "Results written to results/H1_*.json"
