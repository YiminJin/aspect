#!/usr/bin/env bash
# Serial equivalent of the local batches. Run from the worktree root.
set -euo pipefail
unset PYTHONOPTIMIZE
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg
d=$PWD/refactoring/phase-field-fault/results
p=$d/loading-timescale
r=$(mktemp -d "$PWD/build-18d-XXXXXXXX")
export MPLCONFIGDIR=$r/mpl
echo "$r"
mkdir "$r/work" "$r/local" "$r/data" "$r/logs"
if (( $# == 2 )); then
    parents=$1
    extended=$2
else
    # Rebuild only the required matched 8 µs cases in private space.
    parents=$r/parents
    extended=$r/extended
    mkdir "$parents" "$extended"
    for name in 4-0-6-82-64 4-2-6-82-64 3-0-6-82-128 4-0-6-82-128 \
                3-0-6-30-64 3-0-70-82-64 3-0-6-82-64-8-6; do
        IFS=- read -ra args <<< "$name"
        if [[ $name == 4-0-6-82-64 ]]; then args+=(--secant); fi
        python3 "$d/finite-seed-entry/run.py" "$parents" "${args[@]}"
        python3 "$d/finite-seed-entry/verify_history.py" "$parents/$name"
    done
    for name in 4-0-6-82-64-6-4-0 4-2-6-82-64-6-4-0 3-0-6-82-128-6-4-0 \
                4-0-6-82-128-6-4-0 3-0-6-30-64-6-4-0 3-0-70-82-64-6-4-0 \
                3-0-6-82-64-8-6-0 3-0-6-30-64-8-6-0; do
        python3 "$d/directional-seed-growth/advance.py" "$parents" "$extended/$name"
    done
fi

cases=(8 80 800 80-3-82-6-2 800-3-82-6-2 80-3-30 800-3-30 80-3-82-70 800-3-82-70
       800-3-82-6-1-8-6 80-3-82-6-1-8-6 800-4 800-4-82-6-1-6-4-2
       80-4 80-4-82-6-1-6-4-2 253
       8-3-82-6-1-14-8-0-2-32 8-3-82-6-1-14-8-0-0-32 8-3-82-6-1-14-8-2-0-32)
for name in "${cases[@]}"; do
    if ! python3 "$p/loading.py" "$r/work" "$name" > "$r/logs/$name" 2>&1; then
        # Only the reproduced free-row discrepancy permits this retry.
        python3 "$p/resolve_rows.py" "$r" "$name"
    fi
done
python3 "$p/guard.py" "$r/data"
python3 "$p/checks.py" "$r" controls
python3 "$p/checks.py" "$r" stops
python3 "$p/checks.py" "$r" entries
python3 "$p/snapshot_fields.py" "$r" archive "$parents" "$extended"
python3 "$p/snapshot_fields.py" "$r" "${cases[@]}"
python3 "$p/replay.py" "$r" 8 80 800
python3 "$p/differences.py" "$r" "$parents" "$extended"
python3 "$p/reduce.py" "$r"
python3 "$p/figures.py" "$r/data" "$r/data"
cp "$r/outgoing/split0.npz" "$r/data/split0.npz"
shifted="$r/work/800-4-82-6-1-6-4-2-0-32"
if [[ -f "$shifted/independent.csv" ]]; then
    cp "$shifted/failed_parent.npz" "$r/data/row56_parent.npz"
    cp "$shifted/failed.npz" "$r/data/row56_failed.npz"
fi
echo "$r/data"
