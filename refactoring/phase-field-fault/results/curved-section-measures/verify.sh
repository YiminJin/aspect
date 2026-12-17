#!/usr/bin/env bash
# Run the standalone checks in a fresh directory without touching checkpoints.
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
unset PYTHONOPTIMIZE
here=$(realpath "$(dirname "$0")")
out=$(mktemp -d "$PWD/build-17a-XXXXXXXX")
export MPLCONFIGDIR="$out/mpl"
echo "Results in $out/data"
python3 "$here/../fixed-load-damage-feedback/regression.py"
python3 "$here/kinematics.py" "$out/data"
python3 "$here/radial.py" "$out/data"
python3 "$here/compare.py" "$out/data"
python3 "$here/figure.py" "$out/data"
echo "Verified $out/data"
