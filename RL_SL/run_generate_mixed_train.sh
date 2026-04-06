#!/bin/bash
# run_generate_mixed_train.sh – Generate training graphs for WS, RGG, and ER
# (BA training graphs already exist in variable_networks/).
#
# Files are named  varnet_<n>nodes_<idx>.txt  (no tag = training split).
# Test graphs (tag=test) are already in variable_networks_{ws,rgg,er}/.
#
# Submit (runs fast, no GPU needed):
#   bash run_generate_mixed_train.sh
# OR as a slurm job:
#   sbatch --partition=disco.med --mem=4G --time=00:30:00 run_generate_mixed_train.sh

set -e

cd ~/DiSNet

eval "$(/itet-stor/$USER/net_scratch/conda/bin/conda shell.bash hook)"
conda activate RL_SL

cd RL_SL

SIZES="3 4 5 6 7 8 9 10 20"
PER_SIZE=50
SEED=123    # different seed from test generation (seed=42 used for test sets)

echo "======================================================================"
echo "Generating TRAINING graphs for WS / RGG / ER"
echo "  Sizes:    ${SIZES}"
echo "  Per size: ${PER_SIZE}"
echo "  Seed:     ${SEED}  (distinct from test-set seed=42)"
echo "======================================================================"

for TOPO in ws rgg er; do
    echo ""
    echo "--- ${TOPO^^} training graphs → variable_networks_${TOPO}/ ---"
    python3 generate_variable_networks.py \
        --topology-model "${TOPO}" \
        --sizes ${SIZES} \
        --per-size ${PER_SIZE} \
        --seed ${SEED} \
        --tag "" \
        --out-dir "variable_networks_${TOPO}" \
        --no-plots
done

echo ""
echo "======================================================================"
echo "Done. Training graph counts:"
for TOPO in ws rgg er; do
    COUNT=$(ls variable_networks_${TOPO}/varnet_*_[0-9]*.txt 2>/dev/null | \
            grep -v test | wc -l)
    echo "  variable_networks_${TOPO}/: ${COUNT} training files"
done
echo "======================================================================"
