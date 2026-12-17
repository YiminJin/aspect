#!/usr/bin/env bash
# Run from the worktree root. Pass an audited Stage 18B work directory to reuse it.
set -euo pipefail
unset PYTHONOPTIMIZE
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg
d=$PWD/refactoring/phase-field-fault
b=$d/results/finite-seed-entry
p=$d/results/directional-seed-growth
r=$(mktemp -d "$PWD/build-18c-XXXXXXXX")
export MPLCONFIGDIR=$r/mpl
mkdir "$r/work" "$r/local" "$r/check"
echo "$r"
parents=${1:-"$r/parents"}
for name in 3-0-6-82-64 4-0-6-82-64 4-2-6-82-64 3-0-6-82-128 4-0-6-82-128 \
            3-0-6-30-64 3-0-70-82-64 3-0-6-82-64-8-6; do
    if [[ $# -gt 0 ]]; then
        test -d "$parents/$name"
        continue
    fi
    mkdir -p "$parents"
    IFS=- read -ra args <<< "$name"
    case "$name" in
        [34]-0-6-82-64) args+=(--secant) ;;
    esac
    python3 "$b/run.py" "$parents" "${args[@]}"
    python3 "$b/verify_history.py" "$parents/$name"
    python3 "$b/variations.py" "$parents/$name"
done

# This is the original rejected control. Keep the actual failure and its parent.
if python3 "$p/original.py" "$parents" "$r/original" > "$r/original.log" 2>&1; then
    echo "Original residual passed on this machine. Check the archived rejection separately."
    exit 1
fi
test -s "$r/original/failed.npz"
cp "$r/original/residual.csv" "$r/check"
python3 "$p/diagnose.py" "$r" "$parents" "$r/check"

for name in 3-0-6-82-64-6-4-0 4-0-6-82-64-6-4-0 4-2-6-82-64-6-4-0 \
            3-0-6-82-128-6-4-0-64 3-0-6-82-128-6-4-0 4-0-6-82-128-6-4-0 \
            3-0-6-30-64-6-4-0 3-0-70-82-64-6-4-0 \
            3-0-6-82-64-8-6-0 3-0-6-82-64-6-6-0 3-0-6-30-64-8-6-0 \
            3-0-6-82-64-8-6-2 3-0-6-30-64-8-6-2 \
            2-0-6-82-64-14-8-2 2-0-6-82-64-14-8-0 \
            2-0-6-30-64-14-8-2 2-0-6-30-64-14-8-0; do
    if ! python3 "$p/advance.py" "$parents" "$r/work/$name" 2>&1 | tee "$r/work/$name.log"; then
        # Identify a physical stop from the proposal, without accepting that trial.
        [[ $name == *-6-82-64-*-2 && -s $r/work/$name/stopped.csv ]]
        python3 "$p/limits.py" "$r/work" "$r/check"
    fi
done
python3 "$p/limits.py" "$r/work" "$r/check"
python3 "$p/observe.py" "$parents" "$r/work"/*/
python3 "$p/control.py" "$r/work" "$r/check"
python3 "$p/restart.py" "$r" "$r/check"
python3 "$p/restart.py" --repeat "$r" "$r/check"
python3 "$p/local.py" "$r/work/3-0-6-82-64-6-4-0" "$r/local" \
    x175-travelDc x175-020 half-020 one-002 one-020 acceleration one-slip10 one-travelDc
for name in 4-2-6-82-64-6-4-0 4-0-6-82-128-6-4-0; do
    python3 "$p/local.py" "$r/work/$name" "$r/local" acceleration
done
python3 "$p/local.py" "$r/work/2-0-6-82-64-14-8-2" "$r/local" acceleration one-002 one-020
python3 "$p/diagnose.py" "$r" "$parents" "$r/check"
python3 "$p/collect.py" "$r" "$r/check"
python3 "$p/figure.py" "$r/check"
echo "Results in $r/check"
