#!/bin/bash
#SBATCH --job-name=rl_gnn_H_smoke
#SBATCH --output=logs/slurm_gnn_H_smoke_%j.out
#SBATCH --error=logs/slurm_gnn_H_smoke_%j.err
#SBATCH --ntasks=1
#SBATCH --partition=disco.med
#SBATCH --gres=gpu:1
#SBATCH --constraint="geforce_rtx_3090|titan_rtx|tesla_v100"
#SBATCH --mem=16G
#SBATCH --time=01:00:00

# Smoke test for MMPP background load (Phase 1).
# Trains for 30 k steps using the H1 config (G1 + MMPP) to verify:
#   • No crashes from dynamic_channel.py / config imports
#   • current_load values flow through to run_rl_live.py slowdown
#   • Mean episode latency is ~10–50% higher than G1 baseline (load effect)
#   • Reward / entropy curves look normal
#
# Run:  sbatch run_gnn_H_smoke.sh
# Check:  tail -f logs/slurm_gnn_H_smoke_<id>.out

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
mkdir -p logs checkpoints/variable_networks_gnn_H_smoke results

RUN_TAG="varnet-gnn-H-smoke-$(date +%Y%m%d-%H%M)"
CKPT_DIR="variable_networks_gnn_H_smoke"
BEST_REL="${CKPT_DIR}/${RUN_TAG}_best.pt"
FINAL_REL="${CKPT_DIR}/${RUN_TAG}_final.pt"

echo "Run tag: ${RUN_TAG}"
echo ""
echo "======================================================================"
echo "Train GNN-H smoke  lr=2e-4  entropy=0.08  clip=0.2  100k steps  MMPP ON"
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
echo "Quick eval on BA test graphs (verify latency reflects load slowdown)"
echo "======================================================================"
python3 evaluate.py \
    --variable-networks \
    --model "checkpoints/${BEST_REL}" \
    --episodes 50 \
    --device cuda \
    --offline \
    --plot-dir plots/variable_networks_gnn_H_smoke \
    --save-json results/H_smoke_ba.json

echo ""
echo "Smoke test completed at: $(date)"
echo "Check results/H_smoke_ba.json — mean latency should be higher than G1/G2 baseline."
echo "======================================================================"
