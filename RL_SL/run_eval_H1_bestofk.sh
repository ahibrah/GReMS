#!/bin/bash
#SBATCH --job-name=eval_H1_bok
#SBATCH --output=logs/slurm_eval_H1_bok_%j.out
#SBATCH --error=logs/slurm_eval_H1_bok_%j.err
#SBATCH --ntasks=1
#SBATCH --partition=cpu.normal
#SBATCH --mem=16G
#SBATCH --time=3:00:00

set -e
cd ~/DiSNet
eval "$(/itet-stor/$USER/net_scratch/conda/bin/conda shell.bash hook)"
conda activate RL_SL
export WANDB_DIR="/scratch/${USER}/wandb_dir"
cd RL_SL
mkdir -p logs results

BEST_CKPT="checkpoints/variable_networks_gnn_H1/varnet-gnn-H1-20260406-1330_best.pt"

echo "=== Best-of-k sweep on H1 (BA in-distribution) ==="
for K in 1 5 10 20; do
    echo ""
    echo "--- k=${K} ---"
    python3 evaluate.py \
        --variable-networks \
        --model "${BEST_CKPT}" \
        --episodes 100 \
        --device cpu \
        --offline \
        --best-of-k ${K} \
        --save-json "results/H1_ba_bok${K}.json"
done

echo ""
echo "=== Best-of-k sweep on H1 (WS — worst topology) ==="
for K in 1 5 10 20; do
    echo ""
    echo "--- k=${K} ---"
    python3 evaluate.py \
        --variable-networks \
        --model "${BEST_CKPT}" \
        --topology-tag test \
        --networks-dir "variable_networks_ws" \
        --episodes 100 \
        --device cpu \
        --offline \
        --best-of-k ${K} \
        --save-json "results/H1_ws_bok${K}.json"
done

echo ""
echo "=== Best-of-k sweep on H1 (ER — worst topology) ==="
for K in 1 5 10 20; do
    echo ""
    echo "--- k=${K} ---"
    python3 evaluate.py \
        --variable-networks \
        --model "${BEST_CKPT}" \
        --topology-tag test \
        --networks-dir "variable_networks_er" \
        --episodes 100 \
        --device cpu \
        --offline \
        --best-of-k ${K} \
        --save-json "results/H1_er_bok${K}.json"
    done

echo ""
echo "=== Summary ==="
python3 -c "
import json
print('%-6s %-6s %-12s %-14s %-12s' % ('k', 'Topo', 'RL mean(ms)', 'DiSNet(ms)', 'vs DiSNet'))
print('-'*55)
for topo in ['ba', 'ws', 'er']:
    for k in [1, 5, 10, 20]:
        path = 'results/H1_%s_bok%d.json' % (topo, k)
        d = json.load(open(path))
        rl  = d['mean_rl_lat_s'] * 1000
        dis = (d.get('mean_disnet_lat_s') or 0) * 1000
        impr = d.get('mean_impr_vs_disnet_pct', float('nan'))
        print('%-6d %-6s %-12.1f %-14.1f %+.1f%%' % (k, topo.upper(), rl, dis, impr))
    print()
"

echo "Completed at: $(date)"
