#!/usr/bin/env bash
# Run from the worktree root with the matching Release SDK and pilot plugin.
set -eu
: "${SDK:?Release build directory}" "${PLUGIN:?matched pilot library}" "${OUT:?fresh absolute output directory}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 DEAL_II_NUM_THREADS=1 MKL_NUM_THREADS=1
export ASPECT_SOURCE_DIR=$PWD
r=$PWD/refactoring/phase-field-fault/results/trace-mpi-stress-and-knot-force
archive=$PWD/build-maxwell-curve/fine-grid-correction/final
mkdir "$OUT"
python3 "$r/anchor.py" "$archive" > "$OUT/anchors.txt"
python3 "$r/instrument.py" "$OUT/traced" "$SDK" > "$OUT/build.log" 2>&1
for n in 1 2; do
  TRACE_CANONICAL="$OUT/fine1/output" python3 benchmarks/growing_fault/nodal_friction/run.py \
    "$OUT/traced/aspect-trace" "$PLUGIN" "$OUT/fine$n" --mode signed-rsf --sense 1 --speed 6 \
    --duration .01 --order 6 --cells 128 --ranks "$n" --solver 'distributed Krylov'
done
mkdir "$OUT/tables"
python3 "$r/stress.py" "$OUT" "$archive" "$OUT/tables" > "$OUT/stress.log"
python3 "$r/knot.py" "$OUT" "$archive" "$OUT/tables" > "$OUT/knot.log"
MPLBACKEND=Agg python3 "$r/plot.py" "$OUT" "$OUT/tables"
