#!/bin/bash
#SBATCH --job-name=eval_topologies
#SBATCH --output=logs/slurm_eval_topologies_%j.out
#SBATCH --error=logs/slurm_eval_topologies_%j.err
#SBATCH --ntasks=1
#SBATCH --partition=disco.med
#SBATCH --gres=gpu:1
#SBATCH --constraint="geforce_rtx_3090|titan_rtx|tesla_v100"
#SBATCH --mem=8G
#SBATCH --time=06:00:00

# Topology-generalisation evaluation for GNN D1-D4 (zero-shot).
# Networks are already generated in variable_networks_ws/rgg/er/ (tag=test).
# DiSNet/MODNN baselines run on 3-10 node graphs; skipped on 20 nodes.
#
# Submit:  sbatch run_eval_topologies.sh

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

CKPT_D1="checkpoints/variable_networks_gnn_D1/varnet-gnn-D1-20260324-1310_best.pt"
CKPT_D2="checkpoints/variable_networks_gnn_D2/varnet-gnn-D2-20260324-1310_best.pt"
CKPT_D3="checkpoints/variable_networks_gnn_D3/varnet-gnn-D3-20260324-1310_best.pt"
CKPT_D4="checkpoints/variable_networks_gnn_D4/varnet-gnn-D4-20260324-1310_best.pt"

EPISODES=100

for MODEL in D1 D2 D3 D4; do
    eval CKPT=\$CKPT_${MODEL}
    for TOPO in ws rgg er; do
        echo ""
        echo "======================================================================"
        echo "  GNN-${MODEL} | ${TOPO^^} topology"
        echo "  Checkpoint: ${CKPT}"
        echo "======================================================================"
        python3 evaluate.py \
            --variable-networks \
            --model "${CKPT}" \
            --topology-tag test \
            --networks-dir "variable_networks_${TOPO}" \
            --episodes ${EPISODES} \
            --device cuda \
            --offline \
            --plot-dir "plots/variable_networks_gnn_${MODEL}_${TOPO}"
    done
done

echo ""
echo "======================================================================"
echo "All topology evaluations completed at: $(date)"
echo "======================================================================"
