#!/usr/bin/env bash
# From the worktree root. Optional arguments are the archived 18D and 18E roots.
set -eu
if [[ $# != 0 && $# != 2 ]]; then
    echo "usage: bash $0 [18D-root 18E-root]" >&2
    exit 2
fi
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export DEAL_II_NUM_THREADS=1 MPLBACKEND=Agg PYTHONDONTWRITEBYTECODE=1
unset PYTHONOPTIMIZE
f=refactoring/phase-field-fault/results/section-birth-age
z=$(mktemp -d "$PWD/build-18f-XXXXXXXX")
echo "Private run in $z"
export MPLCONFIGDIR=$z/mpl
mkdir "$z/work" "$z/data" "$z/logs"
python3 "$f/experiment.py" "$z" prepare

solve() {
    python3 "$f/experiment.py" "$z" "$1" "$2" > "$z/logs/$1:$2" 2>&1
    tail -1 "$z/logs/$1:$2"
}

solve 8 1
if [[ $# == 2 ]]; then
    python3 "$f/control_paths.py" "$z" baseline "$(realpath "$1")"
    python3 "$f/control_paths.py" "$z" reuse "$(realpath "$2")"
fi

keys=(8 8-4 8-3-82-6-2 8-4-82-6-1-6-4-2 8-5 8-4-82-6-2)
for box in 8-4 6-6 9-8 12-8; do
    for grid in 3 4; do
        keys+=("8-$grid-82-6-1-$box")
    done
done
for key in "${keys[@]}"; do
    if [[ $key != 8 ]]; then
        case "$key" in
            8-4|8-3-82-6-2|8-4-82-6-1-6-4-2|8-4-82-6-2) solve "$key" 1 ;;
            *) if [[ $# == 0 ]]; then solve "$key" 1; fi ;;
        esac
    fi
    solve "$key" 0.1
    solve "$key" 10
    python3 "$f/birth_observers.py" "$z" "$key"
    python3 "$f/release.py" "$z" "$key"
done
python3 "$f/entry_probes.py" "$z"
python3 "$f/entry_probes.py" "$z" contact
python3 "$f/corner.py" "$z"
python3 "$f/front_bounds.py" "$z"
python3 "$f/comparisons.py" "$z"
python3 "$f/check_exports.py" "$z/data"
python3 "$f/figures.py" "$z/data" "$z/data"
