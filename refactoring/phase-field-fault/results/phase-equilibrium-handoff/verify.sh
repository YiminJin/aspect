#!/usr/bin/env bash
# Run from the repository root. Never reuse a previous result directory.
set -euo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg
unset PYTHONPATH
d=refactoring/phase-field-fault
t=$d/results/phase-equilibrium-handoff
w=$(mktemp -d /tmp/rf15d-XXXXXXXX)
echo "Scratch directory $w"
export MPLCONFIGDIR=$w/mpl
mkdir "$w/data"
if test -f "$d/at1_profile_check.py"
then
    python3 "$d/at1_profile_check.py" > "$w/data/companion.txt"
fi
python3 "$t/checks.py" "$w/data"
python3 "$t/loading.py" "$w/sections"
python3 "$t/loading.py" "$w" collect
python3 "$t/transfer.py" "$w"
python3 "$t/transfer.py" example "$w" > "$w/data/example.txt"
python3 "$t/figure.py" "$w/data"
echo "Results in $w/data and $w/comparison.png"
