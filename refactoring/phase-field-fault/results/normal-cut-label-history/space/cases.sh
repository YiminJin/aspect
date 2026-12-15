#!/bin/bash
# Run from the ASPECT root using one numerical worker.
set -euo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg
g=$(dirname "$0")
w=$1
mkdir -p "$w"
export MPLCONFIGDIR=$w/mpl
for mesh in 16-4-256 32-8-512 32-4-256 16-8-256 16-4-128 16-4-512 48-8-512; do
    for rule in own cut; do
        python3 -u "$g/solve.py" "$w" "$rule-$mesh-2e-7"
    done
done
for mesh in 16-4-256 32-8-512; do
    for rule in own cut; do
        python3 -u "$g/solve.py" "$w" "$rule-$mesh-2e-8"
    done
done
for mesh in 32-8-192 64-8-384; do
    python3 -u "$g/solve.py" "$w" "cut-$mesh-2e-7"
done
python3 "$g/compare.py" "$w" "$w"
python3 "$g/figure.py" "$w"
