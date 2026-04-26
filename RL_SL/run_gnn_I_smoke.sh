#!/bin/bash
#SBATCH --job-name=rl_gnn_I_smoke
#SBATCH --output=logs/slurm_gnn_I_smoke_%j.out
#SBATCH --error=logs/slurm_gnn_I_smoke_%j.err
#SBATCH --ntasks=1
#SBATCH --partition=disco.med
#SBATCH --nodelist=tikgpu07
#SBATCH --gres=gpu:1
#SBATCH --mem=16G
#SBATCH --time=01:00:00

# Smoke test for I1: verifies the 598-dim observation changes work end-to-end.
#
# What to check in the log (grep for these lines):
#
#   [1] obs_dim=598
#       Confirms the new encoder (effective_capacity + cumul_flops) loaded correctly.
#       If you see 553 the old encoder is still active.
#
#   [2] mean_node_load=0.XX  (should be 0.2–0.4)
#       Confirms MMPP is running and nodes carry background load.
#       If always 0.0 the load model is not advancing.
#
#   [3] mean_latency ~3000–6000 ms in early rollouts, trending down
#       Confirms the latency model runs correctly with the new obs.
#       NaN or 0 means a crash in run_rl_live.py.
#
#   [4] reward is NOT nan/inf in any rollout line
#       Confirms no division-by-zero in effective_capacity encoding.
#
#   [5] entropy decreasing (even slightly) over the 100k steps
#       Confirms the policy gradient is flowing through the new 598-dim input.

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
export WANDB_DIR="/scratch/${USER}/wandb_dir"
export WANDB_CACHE_DIR="${WANDB_DIR}/.cache"
mkdir -vp "${WANDB_CACHE_DIR}"

cd RL_SL
mkdir -p logs checkpoints/variable_networks_gnn_I_smoke results plots/variable_networks_gnn_I_smoke

RUN_TAG="varnet-gnn-I-smoke-$(date +%Y%m%d-%H%M)"
CKPT_DIR="variable_networks_gnn_I_smoke"
BEST_REL="${CKPT_DIR}/${RUN_TAG}_best.pt"
FINAL_REL="${CKPT_DIR}/${RUN_TAG}_final.pt"

echo "Run tag: ${RUN_TAG}"
echo ""
echo "======================================================================"
echo "Train GNN-I smoke  obs=598  lr=2e-4  entropy=0.08  clip=0.2  100k steps"
echo "Check log for: obs_dim=598, mean_node_load>0, no NaN reward, entropy decreasing"
echo "======================================================================"
python3 train.py \
    --variable-networks \
    --topology-models ba ws rgg er \
    --timesteps 100000 \
    --rollout 512 \
    --batch-size 512 \
    --lr 2e-4 \
    --seed 42 \
    --device cuda \
    --offline \
    --entropy-coeff 0.08 \
    --clip-eps 0.2 \
    --best-model-path "${BEST_REL}" \
    --final-model-path "${FINAL_REL}" \
    --wandb-project rl-gnn \
    --wandb-run-name "${RUN_TAG}"

echo ""
echo "======================================================================"
echo "Quick eval — confirms model runs inference with new obs dim"
echo "Check: mean_rl_lat_s is a valid number (not NaN), episodes complete"
echo "======================================================================"
python3 evaluate.py \
    --variable-networks \
    --model "checkpoints/${BEST_REL}" \
    --episodes 20 \
    --device cuda \
    --offline \
    --best-of-k 5 \
    --plot-dir plots/variable_networks_gnn_I_smoke \
    --save-json results/I_smoke_ba.json

echo ""
echo "======================================================================"
echo "SMOKE SUMMARY"
echo "======================================================================"
python3 -c "
import json
d = json.load(open('results/I_smoke_ba.json'))
rl  = d.get('mean_rl_lat_s', 'MISSING')
dis = d.get('mean_disnet_lat_s', 'N/A')
print('[1] mean_rl_lat_s  = %s  (expect 3-6s, not NaN)' % rl)
print('[2] mean_disnet    = %s' % dis)
if isinstance(rl, float) and 1.0 < rl < 15.0:
    print('[PASS] Latency is in valid range')
else:
    print('[FAIL] Latency out of range or missing')
"

echo ""
echo "Smoke test completed at: $(date)"
echo "======================================================================"
