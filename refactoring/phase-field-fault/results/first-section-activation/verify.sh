#!/usr/bin/env bash
set -euo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg
unset PYTHONOPTIMIZE
here=$(realpath "$(dirname "$0")")
out=$(mktemp -d "$PWD/build-18a-XXXXXXXX")
export MPLCONFIGDIR="$out/mpl"
mkdir "$out/data"
echo "Stage 18A output in $out/data"
python3 "$here/section_checks.py" "$out/data"
python3 "$here/events.py" "$out/data"
python3 "$here/study.py" "$out/data"
python3 "$here/figure.py" "$out/data"
if [[ -d "$here/data" ]]; then
    diff -qr "$here/data" "$out/data"
fi
