#!/bin/bash
# run_generate_connectivity_sets.sh – Generate BA test sets with different
# m values (connectivity levels) for connectivity-level generalisation.
#
# Training used BA_M=2. We test zero-shot on M=1 (sparse/tree-like)
# and M=3, M=4 (denser/more interconnected) to probe how sensitive the
# policy is to graph connectivity beyond the training distribution.
#
# Output dirs:
#   variable_networks_ba_m1/  (varnet_<n>nodes_test_<idx>.txt)
#   variable_networks_ba_m3/
#   variable_networks_ba_m4/
#
# Submit:
#   bash run_generate_connectivity_sets.sh

set -e

cd ~/DiSNet

eval "$(/itet-stor/$USER/net_scratch/conda/bin/conda shell.bash hook)"
conda activate RL_SL

cd RL_SL

SIZES="3 4 5 6 7 8 9 10 20"
PER_SIZE=10    # 10 per size = 80+10 total, consistent with other test sets
SEED=42

echo "======================================================================"
echo "Generating BA test sets with different m values (connectivity levels)"
echo "  Sizes:    ${SIZES}"
echo "  Per size: ${PER_SIZE}"
echo "  Seed:     ${SEED}"
echo "======================================================================"

for M in 1 3 4; do
    echo ""
    echo "--- BA_M=${M} test graphs → variable_networks_ba_m${M}/ ---"
    python3 generate_variable_networks.py \
        --topology-model ba \
        --ba-m "${M}" \
        --sizes ${SIZES} \
        --per-size ${PER_SIZE} \
        --seed ${SEED} \
        --tag test \
        --out-dir "variable_networks_ba_m${M}" \
        --no-plots
done

echo ""
echo "======================================================================"
echo "Done. Generated:"
for M in 1 3 4; do
    COUNT=$(ls variable_networks_ba_m${M}/*.txt 2>/dev/null | wc -l)
    echo "  variable_networks_ba_m${M}/: ${COUNT} files"
done
echo "======================================================================"
