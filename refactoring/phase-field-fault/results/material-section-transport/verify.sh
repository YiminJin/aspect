#!/usr/bin/env bash
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
unset PYTHONOPTIMIZE
here=$(realpath "$(dirname "$0")")
out=$(mktemp -d "$PWD/build-17d-XXXXXXXX")
export MPLCONFIGDIR="$out/mpl"
python3 "$here/study.py" "$out/data"
python3 "$here/figure.py" "$out/data"
echo "Recorded $out/data"
