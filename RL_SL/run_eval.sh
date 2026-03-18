#!/bin/bash
#SBATCH --job-name=disnet_eval
#SBATCH --output=logs/slurm_eval_%j.out
#SBATCH --error=logs/slurm_eval_%j.err
#SBATCH --ntasks=1
#SBATCH --account=projects
#SBATCH --mem=8G
#SBATCH --time=02:00:00

# Evaluate the best saved checkpoint on unseen 20-node topologies.
# Compares RL agent vs DiSNet (live) vs MODNN (live).
#
# We evaluate on CPU intentionally: IoT devices have no GPU, so CPU timing
# yields realistic inference-time estimates without needing DEVICE_PACE_RATE
# to bridge the gap.  Both the RL agent and DiSNet baseline are timed on the
# same CPU, so the comparison remains fair.
#
# Submit:  sbatch run_eval.sh

echo "======================================================================"
echo "Job ID:    $SLURM_JOB_ID"
echo "Job Name:  $SLURM_JOB_NAME"
echo "Node:      $SLURM_NODELIST"
echo "Start:     $(date)"
echo "======================================================================"

set -e
cd /work/projects/ahibrahim/DiSNet
source Split_Learning_linux/bin/activate

echo "Python:  $(python3 --version)"
python3 -c "import torch; print(f'PyTorch: {torch.__version__}  CUDA available but not used for timing')"

cd RL_SL

echo ""
BEST_CKPT="checkpoints/variable_networks_v2/varnet-v4-20260313-1935_best.pt"

echo ""
echo "======================================================================"
echo "Phase 1: Evaluate on variable-topology TEST graphs (3-10 + 20 nodes)"
echo "  Checkpoint: ${BEST_CKPT}"
echo "======================================================================"
python3 evaluate.py \
    --variable-networks \
    --model "${BEST_CKPT}" \
    --episodes 100 \
    --verbose \
    --device cpu \
    --offline

echo ""
echo "======================================================================"
echo "Phase 2: Evaluate on original DiSNet networks"
echo "  Checkpoint: ${BEST_CKPT}"
echo "======================================================================"
python3 evaluate.py \
    --all-networks \
    --model "${BEST_CKPT}" \
    --episodes 100 \
    --verbose \
    --device cpu \
    --plot-dir plots/disnet_networks

echo ""
echo "Plots saved to: plots/variable_networks/ and plots/disnet_networks/"
echo "======================================================================"
echo "Eval completed at: $(date)"
echo "======================================================================"
