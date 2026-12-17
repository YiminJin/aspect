#!/usr/bin/env bash
# Serial regeneration from Stage 18D, 18B and 18C histories. Run at the repository root.
set -euo pipefail
unset PYTHONOPTIMIZE
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg
base=$PWD/refactoring/phase-field-fault/results
p=$base/front-and-walls
prior=$base/loading-timescale
r=$(mktemp -d "$PWD/build-18e-XXXXXXXX")
export MPLCONFIGDIR=$r/mpl
echo "$r"
mkdir "$r/work" "$r/data" "$r/logs" "$r/checks"
sources=("$r" "$1" "$2" "$3")

measure() {
    python3 "$p/native.py" "${sources[@]}" "$1"
    python3 "$p/front_observers.py" "${sources[@]}" "$1"
    python3 "$p/wall.py" "${sources[@]}" "$1"
}

retained=(8 8-3-82-6-1-8-6 8-3-82-6-1-14-8 8-3-82-6-2
          8-4 8-4-82-6-1-6-4-2 8-4-82-6-2
          800 800-3-82-6-1-8-6 800-3-82-6-2 800-4 800-4-82-6-1-6-4-2)
for key in "${retained[@]}"; do
    measure "$key"
done

new=(8-3-82-6-1-8-4 8-3-82-6-1-6-6
     8-4-82-6-1-8-4 8-4-82-6-1-6-6 8-4-82-6-1-8-6
     8-3-82-6-2-6-6 8-3-82-6-2-8-4 8-3-82-6-2-8-6 8-5
     8-{3,4}-82-6-1-{9,12}-{6,8}
     800-3-82-6-1-8-4 800-3-82-6-1-6-6)
for key in "${new[@]}"; do
    if ! python3 "$prior/loading.py" "$r/work" "$key" > "$r/logs/$key" 2>&1; then
        # Only a separately reproduced independent free-row failure permits the split.
        python3 "$prior/resolve_rows.py" "$r" "$key"
    fi
    measure "$key"
done
python3 "$p/restart.py" "$r"
python3 "$p/restart.py" "$r" queues
python3 "$p/entries.py" "$r"
python3 "$p/entries.py" "$r" contact
python3 "$p/interval.py" "${sources[@]}"
python3 "$p/contrasts.py" "${sources[@]}"
python3 "$p/pilot.py" "$r/data"
python3 "$p/figures.py" "$r/data" "$r/data"
echo "$r/data"
