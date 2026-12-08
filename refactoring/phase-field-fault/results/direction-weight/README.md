# Prospective-plane weight at nearly complete damage

Baseline `d9364255aa0c279c5f45580848f923409cee975d`, ASPECT Release, direct growing backend, one thread per rank. The first lost quantity was single-point moment 8. At binary input φ = 1 − 2⁻²⁷ and m = 1 the pinned moment function returned F = 1 and w = 0. The exact complement is 1/36028796616310786. Its square is 7.70371994974050073976 × 10⁻³⁴.

The ordinary growing Newton call to `FaultStageSystem::select_prospective_planes` sums mobile area AF over each entire eligible strip to obtain the signed resistance at the midpoint. For each trial angle β the disk score integrates (u sin 2β + v cos 2β − resistance)². Both the raw sum and its centered form use the same mapped point weight AkC². The material law supplies F and C separately from phase and degradation magnitude. The search is repeated on a changed map. Formation fixes the selected plane in accepted material history.

## Controlled and ordinary FE decisions

Each parenthesized value is the absolute error against the independent equation, before display rounding. F is dimensionless and per point. The disk-weight column sums the indicated points. The single-point score is its raw contribution at β = 0 with v = 2 Pa and zero resistance. A dash in the angle column denotes a moment-only check. The near-full rows use φ = 1 − 2⁻²⁷.

| Input | F (error) | Disk weight in m² (error) | Score in Pa² m² (error) | Selected angle in rad (error) |
|---|---:|---:|---:|---:|
| Intact, A = k = 1 | 0 (0) | 1 (0) | 4 (0) | — |
| φ = ½, A = k = 1 | 0.75 (0) | 0.0625 (0) | 0.25 (0) | — |
| φ = ½, outside disk | 0.75 (0) | 0 (0) | 0 (0) | — |
| Near-full, A = k = 1 | 1 (2.78e−17) | 7.703719949740504e−34 (3.10e−49) | 3.081487979896202e−33 (1.24e−48) | — |
| Fully damaged | 1 (0) | 0 (0) | 0 (0) | — |
| Near-full pair, one and two ranks | 1 (2.78e−17) | 1.540743989948101e−33 (6.20e−49) | 4.257207831615596e−33 (1.16e−48) | 0.168685236155 (5.99e−10) |
| Native FE strip 1, one rank | 1 (<2.78e−17) | 3.294978038900e−34 (8.64e−50) | 4.970970328582e−34 (2.25e−49) | 0.145728394207 (3.03e−9) |
| Native FE strip 1, two ranks | 1 (<2.78e−17) | 3.294978038900e−34 (8.64e−50) | 4.970970328582e−34 (1.01e−49) | 0.145728394942 (2.30e−9) |

The unit test checks both full-strip and disk moments inside and outside the disk, all nine moments for the pair, and scores at zero, +0.23 rad, and the analytic peak. Its cold-creep case puts shears 1 ± 2⁻²⁸ Pa across a dashpot of impedance 2⁵⁵ Pa s/m. With unit mobility the resistance rounds to 1 Pa and the expanded score cancels. The centered variance recovers the leading 2w(2⁻²⁸)². The nonzero single-point weight tolerance is eight binary64 epsilons relative.

The benchmark postprocessor prescribes just two predictors on a private copy of the stage. The ordinary MPI reduction and selector start at zero. For zero dashpot impedance the rate equals the full-strip free rate, the resistance is zero, and the reference peak is ¼ atan(0.8). The pinned executable fails this same probe at **0 rad**. The normal Newton solve on the unmodified two-cell field then exercises 72 positive-weight native quadrature points, split 36 + 36 on two ranks. At 25 ms the pinned executable forms strip 1 at zero. The repaired executable forms it at the angles above. The independent native peak is ¼ atan2(2Σwuv, Σw(v²−u²)) = 0.145728397239 rad. Replacing the partial phase by exactly one gives the legitimate zero disk mass.

## Existing controls

* **Evolving seed.** At 5, 10 and 15 ms every compared balance, field, native value and strip datum agrees exactly with the same-rank baseline. Strip 8 retains −0.147868102854 rad on both layouts.
* **Loaded remesh.** At 5 ms the accepted angles differ on strips 13–17. Strips 13–16 form then and retain those angles at 10 and 15 ms. Strip 17 remains unformed and takes a different angle at each clock. The largest change is +1.23031746e−7 rad on strip 16 at 5 ms on two ranks. The CSV identifies every new decision by strip, step (5 ms per step), rank count and selecting call. It scores **both** accepted angles on the same native field, then repeats on the other build’s field. The independent 55-decimal calculation integrates pointwise and bisects the full-strip signed RSF equation at each angle, including stage age. Captured and ordinary strip tables match exactly. The largest absolute difference between the two direct scores on a common field is 2.4415e−14 Pa² m². The largest error of the production score at its own proposal is 1.0634e−13 Pa² m². The peak comparisons can resolve differently under roundoff.
* **Strict remesh field comparison fails on both layouts.** The first failed row at 5 ms is DG xx stress on cell `25_0:`, component 4, local coefficient 8. On one rank it changes from 2.9083436205302711 to 2.9083440746015201 Pa, a difference of 4.54071e−7 Pa against 2.9084e−7 Pa allowed. On two ranks it changes from 2.9083434044066983 to 2.9083437076665213 Pa, a difference of 3.03260e−7 Pa. The independent endpoint reconstruction uses returned Q2 gradients, the selected planes, phase and section resistance, then solves the native DG mass projection. It reproduces all four stored values within 8e−14 Pa. The different returned fields exceed the existing budget even though each row agrees with its own discrete equation. The same comparison also flags later native and DG stresses.
* **Frozen cohesive.** Two ranks, four prescribed planes, three accepted 25 ms steps. Every beta remains exactly zero. All compared fields, native histories, section values and balances agree exactly with the frozen baseline.
* **Other references.** The pressure-profile score and receiving-slab transport checks pass on one and two ranks. The state-free forward/reverse growing checks also pass, with maximum absolute pointwise direction error 7.69e−9 rad. The subsequent mature endpoint assertion in that script fails on both ranks. At 12.5 ms it expects 0.190875 m/s while both the pinned and repaired solvers give 0.1911875 m/s. The current imposed traction is sampled at 6.25 ms; the mature checker uses endpoint time. The mature solver takes a separate call path.

Review the strict remesh comparison before accepting a new field reference. The prescribed-row solver organization remains a separate follow-up.

## Run commands

Run from the ASPECT worktree. These commands use the preserved frozen-increment binary (SHA-256 `ee84a433f4a720e27be2284a0711ef12ad9646c9a90f174cdc60dd39f5bcbda3`), the configured Release build and its MPI wrapper. The original destination was `build-direction-weight`; choose a fresh destination for a replay. The wrapper pins one thread/rank to cores 8 and 10.

```sh
source build-pressure-velocity/env-bulk.sh
w=$PWD/build-direction-weight-replay
release=$PWD/build-maxwell-curve/release
old=$PWD/build-frozen-phase/prefix/bin/aspect-release
oldplugin=$PWD/build-frozen-phase/dashpot/libgrowing_fault_checks.release.so
bench=$PWD/benchmarks/growing_fault
e=$PWD/refactoring/phase-field-fault/results/direction-weight
mkdir -p "$w/prefix/bin" "$w/unit"
ln -s "$PWD/data" "$w/prefix/data"
ln -s "$PWD/benchmarks" "$w/prefix/benchmarks"
cmake --build "$release" --target aspect.exe.release -j2
exe=$w/prefix/bin/aspect-release
cp "$release/aspect-release" "$exe"
(cd "$w/unit" && "$exe" --test)
cmake -S "$bench" -B "$w/plugin" -DAspect_DIR="$release" -DCMAKE_BUILD_TYPE=Release
cmake --build "$w/plugin" -j2
plugin=$w/plugin/libgrowing_fault_checks.release.so
for n in 1 2; do
  for test in seed remesh; do
    for side in base new; do
      run=$exe
      if [ "$side" = base ]; then run=$old; fi
      taskset -c 8 python3 -B "$bench/check_linear_backends.py" run "$run" "$w/$side-$test-$n" \
        --case "$test" --solver direct --steps 3 --ranks "$n" --mpiexec "$mpi" --plugin "$oldplugin"
    done
    # remesh reports the first failed xx row, and exits nonzero.
    python3 -B "$bench/check_linear_backends.py" compare "$w/base-$test-$n/output" "$w/new-$test-$n/output"
  done
done
```

For the manufactured and ordinary near-full controls, flatten the two existing include files and specify the built plugin. The postprocessor modifies its private stage only. Removing its name exercises just the ordinary FE solve.

```sh
PYTHONPATH="$bench" python3 -B - "$bench" "$plugin" "$w" <<'PY'
from pathlib import Path
import sys
from check_linear_backends import parameter_text
bench, plugin, w = map(Path, sys.argv[1:])
(w/'pair.prm').write_text(parameter_text(bench/'direction_weight.prm')
                          + f'\nset Additional shared libraries = {plugin}\n')
PY
sed 's/, two point fault direction//' "$w/pair.prm" > "$w/native.prm"
run_input() {
  mkdir -p "$4"
  cp "$3" "$4/input.prm"
  echo "set Output directory = $4/output" >> "$4/input.prm"
  "$mpi" -np "$1" "$2" "$4/input.prm" > "$4/log" 2>&1
}
for n in 1 2; do
  run_input "$n" "$exe" "$w/pair.prm" "$w/near$n"
  run_input "$n" "$old" "$w/native.prm" "$w/native-oldnear-$n"
done
# Expected nonzero exit. The log prints the skipped angle before the assertion.
run_input 1 "$old" "$w/pair.prm" "$w/nearold"
frozen=$PWD/build-frozen-phase/clean/imposed-growing-2
run_input 2 "$exe" "$frozen/case.prm" "$w/frozen"
python3 -B "$bench/check_linear_backends.py" compare "$frozen/output" "$w/frozen/output"
```

The following observer builds replace only the selector translation unit in private executables. Each output shard identifies the call, owning rank, strip, cell, quadrature point, mapped area, kernel, original phase, and seed-frame predictor. The score audit reads accepted ages and clocks from the actual runs. It checks the captured angles against the uninstrumented section tables and reconstructs the failed stress row.

```sh
python3 -B "$e/capture.py" "$release" "$w/capture"
python3 -B "$e/capture.py" "$release" "$w/capture-old" --baseline
cp "$w/capture/aspect-directions" "$w/prefix/bin/aspect-directions"
cp "$w/capture-old/aspect-directions" "$w/prefix/bin/aspect-directions-old"
for n in 1 2; do
  run_input "$n" "$w/prefix/bin/aspect-directions" "$w/native.prm" "$w/native-near-$n"
  run_input "$n" "$w/prefix/bin/aspect-directions" "$w/new-remesh-$n/input.prm" "$w/native-remesh-$n"
  run_input "$n" "$w/prefix/bin/aspect-directions-old" "$w/base-remesh-$n/input.prm" "$w/native-base-$n"
done
run_input 2 "$w/prefix/bin/aspect-directions" "$w/pair.prm" "$w/cap-pair"
python3 -B "$e/scores.py" "$w" "$w/scores.csv"
```

The pressure, growing state-free and transport references use the rebuilt plugins. The last assertion of the state-free script has the mature endpoint discrepancy above.

```sh
cmake -S "$bench/transport" -B "$w/parcel-plugin" -DAspect_DIR="$release" -DCMAKE_BUILD_TYPE=Release
cmake --build "$w/parcel-plugin" -j2
for n in 1 2; do
  taskset -c 8 python3 -B "$bench/check_adiabatic_pressure.py" "$exe" "$plugin" "$w/pressure-$n" profile --ranks "$n" --mpiexec "$mpi"
  MPIEXEC="$mpi" taskset -c 8 python3 -B "$bench/transport/run.py" "$exe" "$w/parcel-plugin/libparcel_probe.release.so" "$w/parcel-$n" --steps 1 --ranks "$n"
  taskset -c 8 python3 -B "$bench/check_state_free.py" "$exe" "$plugin" "$w/state_free-$n" --ranks "$n" --mpiexec "$mpi"
  run_input "$n" "$old" "$w/state_free-$n/mature/input.prm" "$w/native-oldmature-$n"
done
```
