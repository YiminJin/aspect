#!/usr/bin/env bash
# From the worktree root, pass the pinned snapshot, MPI launcher, fresh result
# directory, and optionally the commit 2 result directory for the comparison.
set -euo pipefail
snapshot=$(realpath "$1")
launcher=$(realpath "$2")
work=$(realpath -m "$3")
mkdir -p "$work"
exe=$snapshot/prefix/bin/aspect-release
previous=refactoring/phase-field-fault/results/shared-fault-newton
here=refactoring/phase-field-fault/results/fault-timing-publication
export ASPECT_SOURCE_DIR="$PWD" DEAL_II_NUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
"$previous/growing.sh" "$exe" "$snapshot/plugins/libgrowing_fault_checks.release.so" \
  "$snapshot/plugins/libformed_reduction.release.so" "$work/growing" "$launcher" > "$work/growing.log" 2>&1
PYTHONHASHSEED=0 python3 -B benchmarks/growing_fault/check_history.py "$work/growing/seed-direct-1/output" --active-phase > "$work/projection-check.log"
"$previous/trace-growing.sh" "$exe" "$work/growing/seed-direct-1/input.prm" "$work/seed-trace" > "$work/seed-trace.log" 2>&1
"$previous/trace-growing.sh" "$exe" "$work/growing/limit/one-needed/case.prm" "$work/limit-trace" > "$work/limit-trace.log" 2>&1
python3 -B "$here/trace_growing_publication.py" "$exe" "$work/growing/lifecycle/retry/input.prm" \
  "$work/publication-trace" > "$work/publication-trace.log" 2>&1
if [[ $# == 4 ]]; then
  python3 -B "$here/compare_growing_records.py" "$4" "$work" > "$work/compare-growing.log"
fi
