#!/bin/bash
#SBATCH --job-name=eval_lowbw
#SBATCH --output=logs/slurm_eval_lowbw_%j.out
#SBATCH --error=logs/slurm_eval_lowbw_%j.err
#SBATCH --ntasks=1
#SBATCH --partition=disco.med
#SBATCH --gres=gpu:1
#SBATCH --constraint="geforce_rtx_3090|titan_rtx|tesla_v100"
#SBATCH --mem=8G
#SBATCH --time=02:00:00

# Low-BW ablation experiment:
#   Generate BA test topologies (N=3-10) with narrow uniform BW [10,20] Mbit/s,
#   mimicking DiSNet's design condition (fixed 15 Mbit/s).
#   Evaluate GNN-D2 best checkpoint vs DiSNet and MODNN on these networks.
#
#   Hypothesis: if RL's advantage disappears under uniform low BW, the benefit
#   of the RL agent comes specifically from adapting to bandwidth heterogeneity.
#
# Submit:  sbatch run_eval_lowbw.sh

echo "======================================================================"
echo "Job ID:    $SLURM_JOB_ID"
echo "Job Name:  $SLURM_JOB_NAME"
echo "Node:      $SLURM_NODELIST"
echo "Start:     $(date)"
echo "======================================================================"

set -e

cd ~/DiSNet

eval "$(/itet-stor/$USER/net_scratch/conda/bin/conda shell.bash hook)"
conda activate RL_SL

echo "Python:  $(python3 --version)"
python3 -c "import torch; print(f'PyTorch: {torch.__version__}')"

cd RL_SL
mkdir -p logs

CKPT_D2="checkpoints/variable_networks_gnn_D2/varnet-gnn-D2-20260324-1310_best.pt"
NETS_DIR="variable_networks_lowbw"
PLOT_DIR="plots/variable_networks_lowbw"

# ──────────────────────────────────────────────────────────────────────────────
echo ""
echo "======================================================================"
echo "Step 1: Generate low-BW test networks (N=3-10, BW in [10,20] Mbit/s)"
echo "======================================================================"
python3 generate_lowbw_networks.py \
    --bw-min 10 \
    --bw-max 20 \
    --sizes 3 4 5 6 7 8 9 10 \
    --per-size 10 \
    --seed 999 \
    --out-dir "${NETS_DIR}"

# ──────────────────────────────────────────────────────────────────────────────
echo ""
echo "======================================================================"
echo "Step 2: Evaluate GNN-D2 (best) on low-BW test networks vs DiSNet/MODNN"
echo "  Checkpoint: ${CKPT_D2}"
echo "  Networks:   ${NETS_DIR}"
echo "======================================================================"
python3 evaluate.py \
    --variable-networks \
    --model "${CKPT_D2}" \
    --networks-dir "${NETS_DIR}" \
    --episodes 100 \
    --verbose \
    --device cuda \
    --offline \
    --plot-dir "${PLOT_DIR}"

# ──────────────────────────────────────────────────────────────────────────────
echo ""
echo "======================================================================"
echo "Eval completed at: $(date)"
echo "Plots saved to:    ${PLOT_DIR}"
echo "======================================================================"
