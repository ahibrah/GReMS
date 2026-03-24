#!/bin/bash
#SBATCH --job-name=disnet_eval
#SBATCH --output=logs/slurm_eval_%j.out
#SBATCH --error=logs/slurm_eval_%j.err
#SBATCH --ntasks=1
#SBATCH --partition=disco.med
#SBATCH --gres=gpu:1
#SBATCH --mem=8G
#SBATCH --time=02:00:00

# Evaluate GNN-B and GNN-C best checkpoints on:
#   Phase 1 – variable-topology TEST graphs (3-10 nodes seen + 20-node OOD)
#   Phase 2 – original fixed DiSNet networks
#
# Submit:  sbatch run_eval.sh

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

CKPT_B="checkpoints/variable_networks_gnn/varnet-gnn-B-20260324-0008_best.pt"
CKPT_C="checkpoints/variable_networks_gnn/varnet-gnn-C-20260324-0008_best.pt"

# ──────────────────────────────────────────────────────────────────────────────
echo ""
echo "======================================================================"
echo "Phase 1a: GNN-B  – variable-topology TEST graphs (3-10 nodes + 20-node OOD)"
echo "  Checkpoint: ${CKPT_B}"
echo "======================================================================"
python3 evaluate.py \
    --variable-networks \
    --model "${CKPT_B}" \
    --episodes 100 \
    --verbose \
    --device cuda \
    --offline \
    --plot-dir plots/variable_networks_gnn_B

# ──────────────────────────────────────────────────────────────────────────────
echo ""
echo "======================================================================"
echo "Phase 1b: GNN-C  – variable-topology TEST graphs (3-10 nodes + 20-node OOD)"
echo "  Checkpoint: ${CKPT_C}"
echo "======================================================================"
python3 evaluate.py \
    --variable-networks \
    --model "${CKPT_C}" \
    --episodes 100 \
    --verbose \
    --device cuda \
    --offline \
    --plot-dir plots/variable_networks_gnn_C

# ──────────────────────────────────────────────────────────────────────────────
echo ""
echo "======================================================================"
echo "Phase 2a: GNN-B  – original DiSNet networks"
echo "  Checkpoint: ${CKPT_B}"
echo "======================================================================"
python3 evaluate.py \
    --all-networks \
    --model "${CKPT_B}" \
    --episodes 100 \
    --verbose \
    --device cuda \
    --offline \
    --plot-dir plots/disnet_networks_gnn_B

# ──────────────────────────────────────────────────────────────────────────────
echo ""
echo "======================================================================"
echo "Phase 2b: GNN-C  – original DiSNet networks"
echo "  Checkpoint: ${CKPT_C}"
echo "======================================================================"
python3 evaluate.py \
    --all-networks \
    --model "${CKPT_C}" \
    --episodes 100 \
    --verbose \
    --device cuda \
    --offline \
    --plot-dir plots/disnet_networks_gnn_C

# ──────────────────────────────────────────────────────────────────────────────
echo ""
echo "======================================================================"
echo "Eval completed at: $(date)"
echo "======================================================================"
