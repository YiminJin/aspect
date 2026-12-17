#!/usr/bin/env bash
# The 17A standalone replay also checks the original 16D paired hold.
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
unset PYTHONOPTIMIZE
here=$(realpath "$(dirname "$0")")
bash "$here/../curved-section-measures/verify.sh"
out=$(mktemp -d "$PWD/build-17b-XXXXXXXX")
export MPLCONFIGDIR="$out/mpl"
python3 "$here/study.py" "$out/data"
python3 "$here/figure.py" "$out/data"
echo "Verified $out/data"
