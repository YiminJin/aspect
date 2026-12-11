#!/usr/bin/env bash
set -eu
: "${SDK:?tested Release build}" "${PLUGIN:?matching pilot library}" "${OUT:?fresh absolute directory}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 DEAL_II_NUM_THREADS=1 ASPECT_SOURCE_DIR=$PWD
r=refactoring/phase-field-fault/results/transport-accumulation-mpi-recovery
mkdir -p "$OUT"
python3 "$r/build.py" "$OUT/build" "$SDK" > "$OUT/build.log" 2>&1
for ranks in 1 2; do
  if [[ $ranks == 1 ]]; then export TRACE_TEN_LEGS=1; else unset TRACE_TEN_LEGS; fi
  python3 benchmarks/growing_fault/nodal_friction/run.py "$OUT/build/aspect-diagnostic" "$PLUGIN" \
    "$OUT/fine$ranks" --mode signed-rsf --sense 1 --speed 6 --duration .01 --order 6 --cells 128 \
    --ranks "$ranks" --solver 'distributed Krylov'
done
archive=${ARCHIVE:-$PWD/build-maxwell-curve/trace-mpi-stress}
mkdir -p "$OUT/tables"
python3 "$r/analyze_transport.py" "$OUT" "$archive" "$OUT/tables"
python3 "$r/analyze_recovery.py" "$OUT" "$archive" "$OUT/tables"
python3 "$r/plot.py" "$OUT/tables"
