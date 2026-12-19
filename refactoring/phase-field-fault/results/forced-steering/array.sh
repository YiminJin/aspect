#!/usr/bin/env bash
# Dry run by default. Each task gets its own new output tree.
set -euo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1
unset PYTHONOPTIMIZE
k=$(dirname "$0")
root=$1
out=$2
shift 2
flags=()
if [[ -n "${SLURM_ARRAY_TASK_ID:-}" ]]
then
    flags+=(--index "$SLURM_ARRAY_TASK_ID")
fi
python3 "$k/array19c.py" "$root" "$out" "${flags[@]}" "$@"
