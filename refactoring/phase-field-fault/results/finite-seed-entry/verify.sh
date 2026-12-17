#!/usr/bin/env bash
# Run at the worktree root. All new files stay under a unique build directory.
set -euo pipefail
unset PYTHONOPTIMIZE
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg
d="$PWD/refactoring/phase-field-fault"
p="$d/results/finite-seed-entry"
scratch=$(mktemp -d "$PWD/build-18b-XXXXXXXX")
export MPLCONFIGDIR="$scratch/mpl"
work="$scratch/work"
out="$scratch/data"
mkdir "$work" "$out"
echo "$scratch"
# The assignment's optional cross-check is supplied alongside the task.
if [[ -f "$d/stage18a_time_resolution.py" ]]; then
    (cd "$scratch" && python3 "$d/stage18a_time_resolution.py" "$d/results/first-section-activation")
fi
python3 "$p/time_control.py" "$out"
python3 "$p/pilot.py" "$out"

cases=(
    2-0-6-30-64 3-0-6-30-64 4-0-6-30-64 4-2-6-30-64 3-0-6-30-128
    2-0-6-82-64 3-0-6-82-64 4-0-6-82-64 4-2-6-82-64
    2-0-6-82-128 3-0-6-82-128 4-0-6-82-128 2-0-6-82-256
    2-0-6-82-64-8-6 3-0-6-82-64-8-6
    2-0-70-30-64 3-0-70-30-64 4-0-70-30-64
    2-0-70-82-64 3-0-70-82-64 4-0-70-82-64 4-2-70-82-64
    3-0-70-82-128 3-0-70-82-256
)
for name in "${cases[@]}"; do
    IFS=- read -ra args <<< "$name"
    case "$name" in
        [234]-0-6-82-64) args+=(--secant) ;;
    esac
    python3 "$p/run.py" "$work" "${args[@]}" | tee "$work/$name.log"
    python3 "$p/verify_history.py" "$work/$name"
    python3 "$p/variations.py" "$work/$name"
done
python3 "$p/controls.py" "$work" "$out"
python3 "$p/retry.py" "$out"
python3 "$p/resolve.py" "$work" "$out"
python3 "$p/resolve.py" "$work" "$out" --narrow
python3 "$p/resolve.py" "$work" "$out" --half
python3 "$p/collect.py" "$work" "$out"
python3 "$p/figure.py" "$out"
echo "Review data and plot in $out"
