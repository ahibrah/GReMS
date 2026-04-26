#!/bin/bash
#SBATCH --job-name=sparl_K1_smoke
#SBATCH --output=logs/slurm_SPARL_K1_smoke_%j.out
#SBATCH --error=logs/slurm_SPARL_K1_smoke_%j.err
#SBATCH --ntasks=1
#SBATCH --partition=disco.med
#SBATCH --gres=gpu:1
#SBATCH --nodelist=tikgpu06,tikgpu07,tikgpu09
#SBATCH --mem=16G
#SBATCH --time=01:00:00

# SPARL-K1 smoke test — 100k steps, single GPU, no W&B.
# Purpose: confirm the full RGG-only + dynamic-channel pipeline works
# end-to-end before committing to the 47h 10M-step job.
#
# What to check after this completes (~10-20 min on GPU):
#   1. No crash on import / env init  (obs_dim=732 accepted by model)
#   2. Rewards in the log are finite  (not NaN / inf)
#   3. Entropy > 0 throughout         (policy not immediately collapsing)
#   4. checkpoints/variable_networks_SPARL_K1_smoke/sparl_best.pt  exists
#   5. checkpoints/variable_networks_SPARL_K1_smoke/learning_curve.csv
#      has ~5 rows  (one eval point every 20k steps)
#   6. evaluate_SPARL.py produces a valid JSON with numeric latencies

set -e

echo "======================================================================"
echo "Job ID:   $SLURM_JOB_ID"
echo "Job Name: $SLURM_JOB_NAME"
echo "Node:     $SLURM_NODELIST"
echo "Start:    $(date)"
echo "======================================================================"

cd ~/DiSNet
eval "$(/itet-stor/$USER/net_scratch/conda/bin/conda shell.bash hook)"
conda activate RL_SL
cd RL_SL

mkdir -p logs checkpoints results

echo ""
echo "======================================================================"
echo "Step 1: Train SPARL-K1_smoke  100k steps  RGG only  CUDA"
echo "======================================================================"
python3 train_SPARL.py \
    --run-id        K1_smoke \
    --variable-networks \
    --topology-models rgg \
    --timesteps     100000 \
    --rollout       512 \
    --batch-size    512 \
    --lr            3e-4 \
    --seed          42 \
    --device        cuda \
    --offline \
    --entropy-coeff 0.06 \
    --clip-eps      0.2 \
    --eval-interval 20000 \
    --log-interval  1

SMOKE_CKPT="checkpoints/variable_networks_SPARL_K1_smoke/sparl_best.pt"

echo ""
echo "======================================================================"
echo "Step 2: Quick eval  |  RGG  |  3 sequences  |  no baselines"
echo "======================================================================"
python3 evaluate_SPARL.py \
    --model        "${SMOKE_CKPT}" \
    --run-id       K1_smoke \
    --topology-tag rgg \
    --num-sequences 3 \
    --device       cuda \
    --offline \
    --no-baselines \
    --save-json    results/SPARL_K1_smoke_rgg.json \
    --plot-dir     plots/eval_SPARL_K1_smoke

echo ""
echo "======================================================================"
echo "Smoke test complete.  $(date)"
echo ""
echo "Artifacts:"
echo "  checkpoints/variable_networks_SPARL_K1_smoke/sparl_best.pt"
echo "  checkpoints/variable_networks_SPARL_K1_smoke/learning_curve.csv"
echo "  results/SPARL_K1_smoke_rgg.json"
echo "  plots/eval_SPARL_K1_smoke/"
echo "======================================================================"
