#!/bin/bash
# Use one numerical worker. Intermediate BDF/Radau interpolants use about 1.4 GiB.
set -euo pipefail
here=$(realpath "$(dirname "$0")")
out=$(realpath -m "${1:?supply a fresh scratch path}")
mkdir "$out"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export MPLBACKEND=Agg MPLCONFIGDIR="$out/mpl" PYTHONDONTWRITEBYTECODE=1
for stage in integrate steps limit ceiling figure; do
  python3 "$here/$stage.py" "$out"
done
