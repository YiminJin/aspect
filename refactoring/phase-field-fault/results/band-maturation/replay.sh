#!/usr/bin/env bash
# From the worktree root: replay.sh ASPECT_PREFIX FRESH_WORK [group]
set -euo pipefail
prefix=$(realpath "$1")
work=$(realpath -m "$2")
group=${3:-all}
bench=benchmarks/growing_fault/formed_reduction
report=refactoring/phase-field-fault/results/band-maturation
export OMP_NUM_THREADS=1 DEAL_II_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export MPLCONFIGDIR="$work/matplotlib"
if [[ $group == build || $group == all ]]; then
    mkdir -p "$work"
    cmake -S "$bench" -B "$work/plugin" -DAspect_DIR="$prefix/lib/cmake/Aspect"
    cmake --build "$work/plugin" -j1
fi
aspect="$prefix/bin/aspect-release"
plugin="$work/plugin/libformed_reduction.release.so"
run() {
    local name=$1
    shift
    python3 "$bench/damage_sweep.py" "$aspect" "$plugin" "$work/$name" "$@"
}
if [[ $group == sweep || $group == all ]]; then
    for peak in 20 60 90 95 98; do run "p$peak" --peak ".$peak"; done
    for steps in 2 8 16; do run "p95-$steps" --steps "$steps"; done
    for peak in 20 95; do run "uniform$peak" --peak ".$peak" --ny 4 --uniform; done
fi
if [[ $group == mesh || $group == all ]]; then
    for ny in 32 64 128; do
        for peak in 95 98; do run "p$peak-y$ny" --peak ".$peak" --ny "$ny"; done
    done
    for steps in 8 16; do run "p95-y64-$steps" --ny 64 --steps "$steps"; done
    for peak in 95 98; do run "long-$peak" --peak ".$peak" --length 4 --ny 32; done
fi
if [[ $group == granite || $group == all ]]; then
    for ny in 24 48; do
        for steps in 2 4 8 16; do
            run "rock-$ny-$steps" --granite-profile "$report/granite-profile.csv" --ny "$ny" --steps "$steps"
        done
    done
fi
if [[ $group == fine || $group == all ]]; then
    for steps in 16 32 64; do
        run "fine-$steps" --granite-profile "$report/granite-profile.csv" --ny 24 --steps "$steps" \
            --granite-bulk-tolerance .02 --granite-midpoint-tolerance 1e-12
    done
fi
if [[ $group == control || $group == all ]]; then
    python3 "$bench/run.py" "$aspect" "$plugin" "$work/control" --suite --ridge-solver direct
    python3 "$bench/check.py" "$work/control" "$work/control.csv" --reference "$report/../formed-mechanics/formed-transport-on.csv"
fi
if [[ $group == measure || $group == all ]]; then
    python3 "$bench/check_band.py" --granite-profile "$report/granite-profile.csv" "$work/measured.csv" "$work"/{p[0-9]*,uniform*,long-*,rock-{24,48}-{2,4,8,16},fine-*}
    python3 "$bench/plot_band.py" "$work/measured.csv" "$report/granite-strips.csv" "$work/band-traction.png"
fi
