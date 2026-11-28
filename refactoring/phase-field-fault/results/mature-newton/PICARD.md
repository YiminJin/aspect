# Installed public curved fault

The default Picard calculation and a second calculation with coupled Newton both matched the frozen public curve from `ae676e24095909196f885073b1146babce50292b`. Each accepted 0, 12.5 and 25 ms. At each clock the existing checker compared all five material IDs, 2,304 native samples by cell and quadrature point, and the public header, units and five physical columns. The public and observed Picard label files were byte-identical. The default driver also rejected a phase-fit request on the prescribed curve, a degenerate edge and intersecting edges.

The separate transfer inventory used the default Picard input. All nine columns for all 15 (case, material ID) rows reproduced the frozen CSV exactly. For the public bend, integration split at association boundaries gave 1.21204363318 m against the 1.26223969471 m line measure. The loss from overlapping full normal strips was 0.0479730346285 m, all on the negative side to roundoff. The maximum station discrepancy against independent cut integration was 2.92e-11 m.

Run from the repository root with the Release install and its matching layered observer. The recorded observer was built from `benchmarks/layered_moving_fault` with `-DAspect_DIR="$PWD/build-6b/release"`. Each run used one MPI process and one numerical thread.

```sh
export DEAL_II_NUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
W=$PWD/build-mature-newton
I=$W/install
export ASPECT_SOURCE_DIR="$I"
M=$W/curve-qualification
L=$W/layered/liblayered_moving_fault.release.so
R=$PWD/refactoring/phase-field-fault/results/mature-release
C=$I/benchmarks/fixed_fault/curved_mature
mkdir "$M"
cmake -S "$I/benchmarks/fixed_fault/transfer_work" -B "$M/transfer" \
  -DAspect_DIR="$I/lib/cmake/Aspect" -DCMAKE_BUILD_TYPE=Release
cmake --build "$M/transfer" -j1
P=$M/transfer/libtransfer_work.release.so
python3 -B "$R/run_curve.py" "$I" "$L" "$M/picard" > "$M/picard.log" 2>&1
python3 -BO "$R/measure_slip_return.py" "$I" "$L" "$P" "$M/inventory" > "$M/inventory.log" 2>&1
mkdir "$M/newton"
(
  cd "$M/newton" || exit 1
  cp "$M/picard/observed/case.prm" case.prm
  cat >> case.prm <<'PRM'
subsection Material model
  subsection Phase field fault
    set Mature fault solver = coupled Newton
  end
end
PRM
  "$I/bin/aspect-release" case.prm > run.log 2>&1 &&
    python3 -B "$C/check_public_reference.py" output > "$M/newton.log" 2>&1
)
```
