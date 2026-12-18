#!/usr/bin/env bash
# Run from the worktree root. All native histories are read only.
set -eu
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export DEAL_II_NUM_THREADS=1 MPLBACKEND=Agg PYTHONDONTWRITEBYTECODE=1
unset PYTHONOPTIMIZE
e=refactoring/phase-field-fault/results
g=$e/initial-state-identifiability
h=$e/virtual-displacement-gauges
y=$(realpath -e "${1:-build-18g-c04a52b5d}")
x=$(mktemp -d "$PWD/build-18h-XXXXXXXX")
echo "Private 18H root $x"
export MPLCONFIGDIR=$x/mpl
mkdir "$x/data"
cp "$y/archive" "$x/"
cp "$g/data/frozen.csv" "$x/data/"
python3 "$g/check_tables.py" "$g/data"
python3 "$g/hypotheses.py" "$x" prepare
python3 "$h/archives.py" "$x" "$y"
for action in candidates - + freeze; do
    python3 "$h/fit.py" "$x" "$y" "$action"
done
python3 "$h/sample.py" "$x" "$y"
python3 "$h/verify_gauges.py" "$x" "$y"
python3 "$h/decision.py" "$x" "$y"
python3 "$h/check_exports.py" "$x/data"
python3 "$h/figure.py" "$x/data" "$x"
