# Example 2 deployment and measured startup

The updated archive is `example2_granite.zip` in this directory. Its SHA-256 is `44f314af8b532ba9d8a35f6b57d505ca0873fe1ebb29c2567223d89b3e7d1ce8`. The original workstation deployment under `~/Documents/tmp/pf-rsf/example2_granite.zip` remains intact. The extracted standalone decks retain the original 7.5 µs startup, 25 ms survey, 0.25 ms visualization interval, survey checkpoints and optional compact observer. Comparing every effective explicit setting in the three decks found changes only to the four compositional-field declarations, the initial composition function's leading three zeros, and the exterior tensor. The 25 ms survey duration is still a deployment target.

The startup specimen begins with 52,500,004.2031734 Pa Cartesian shear, zero normal deviatoric stress and 70 MPa compression for friction. The same shear enters with rock crossing the vertical walls. A two-rank run refined the initial 72 cells to 288 and then 738. Total FE size rose to 36,829, including 19,926 new DG stress coefficients. The coupled correction still has 13,800 unknowns and selected distributed Krylov.

| Measurement | First interval, 0–7.5 µs | Second interval, 7.5–15 µs |
|---|---:|---:|
| Tensor transport calls | 1 | 1 |
| SSPRK3 substeps | 0 | 1 |
| Prescribed work (J/m) | 0.590626546159 | 0.590629543904 |
| Frictional dissipation (J/m) | 0.000443029400081 | 0.000443150657526 |
| Transport contribution to storage (J/m) | 0 | −7.38446765e−10 |
| Endpoint projection contribution (J/m) | +5.38561e−14 | +6.28858e−14 |
| Maximum discarded cohesive strain increment | 0 | 7.0773e−20 |

The initial accepted rock velocity is zero throughout, so the first change relative to the previous distributed, transport-off run comes from projecting the endpoint stress. All 48 strips, 31,536 native point strain/slip records and all shared FE fields match at startup and at 7.5 µs. At the first endpoint, the maximum shear stress change is 0.173704750836 Pa at cell `56_2:22`, point 5. Independent least squares used all native points' actual coordinates and area weights on each cell. The xy projection error against the old native state is 0.01126383 Pa m in spatial L2. The new shear agrees with independently projecting the old state within 2.24e−8 Pa (against a 52.5 MPa prestress). All original physical comparison budgets pass at 7.5 µs. The maximum strip speed is 1.000138722255 µm/s on strip 19 (x = 0.609375 m); behind the tip, strip 35 gives +1.000005067856 µm/s.

A same-version restart from generation 01 accepted the second endpoint at 15 µs. Its seven physical CSVs, including both ranks' complete native and FE records, were byte-identical to the uninterrupted trajectory. Each rank used one numerical thread. The Release executable SHA-256 for this run was `38ef9f712e7a4b0f22d0195c0e5a8bfedaac2e68d789398a6ace4adcc2564881`. The extracted compact observer was built with its own CMake build directory against the same installation and had SHA-256 `29a4a2115ce147f66a81eb7b7c4d087ae5a1557bd7a4f78e13ffd91923498b55`.

The 15 µs comparison uses the previous distributed solver (SHA-256 `8080953439d774832cb6830b4a3e8b983ac4e1b880fe1752f609190985549654`) continued from its own 7.5 µs checkpoint. The new computation now sees both its first endpoint projection and motion of that resolved tensor. Maximum native absolute differences in xx, yy, zz and xy are 0.00403271, 0.00314438, 0.00185975 and 0.305379 Pa. The three normal components exceed their original comparison budgets on 26,733, 26,726 and 9,872 points. The maximum pressure change is 0.00125225 Pa. The maximum changes in velocity x and y are 8.0750e−10 and 1.3516e−10 m/s. Pressure and both velocities exceed their original budgets. Neither solver turns a new strip or changes the phase relative to the other. Every strip rate, age, slip, resistance and work term stays within its original tolerance. The largest strip-rate shift is 7.389e−16 m/s (strip 18). Holding the solver choice fixed distinguishes these changes from the separate historical loaded-remesh angle discrepancy.

The observed survey read the same startup checkpoint and accepted 15 µs. All 48 compact rows matched the native time, ID, formation, signed rate and slip exactly. Both ranks wrote their sparse Bernstein patches. Behind the tip, strip 35 gives +1.000015203407 µm/s and accumulated slip 1.50001520345e−11 m. These two intervals test startup, output and continuation. The 25 ms target remains unqualified.

## Replay

Run from the worktree root with a fresh extraction directory. The archive generator refuses to overwrite an existing archive.

```sh
ROOT=$PWD
R=$ROOT/refactoring/phase-field-fault/results/fault-parcel
I=$ROOT/build-fault-parcel/install
T=$ROOT/build-fault-parcel/granite-replay
MPI=/opt/openmpi/5.0.6/bin/mpiexec
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 DEAL_II_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir "$T"
python3 "$R/package_granite.py" "$T/rebuilt.zip"
cmp "$T/rebuilt.zip" "$R/example2_granite.zip"
unzip -q "$T/rebuilt.zip" -d "$T"
cd "$T/example2_granite"
cmake -S plugins/compact_history -B plugins/build -DAspect_DIR="$I/lib/cmake/Aspect" -DCMAKE_BUILD_TYPE=Release
cmake --build plugins/build -j1
for input in granite_startup granite_growth granite_observed; do
  "$I/bin/aspect-release" --validate "$input.prm" || exit 1
done
"$MPI" -n 2 "$I/bin/aspect-release" granite_startup.prm > startup.log 2>&1
python3 -Bu "$R/granite_startup.py" "$ROOT/build-growing-krylov/verified/granite-auto/output" output-granite-startup
mkdir output-resume
cp -a output-granite-startup/restart output-resume/restart
cat > resume.prm <<'PRM'
include granite_startup.prm
set Resume computation = true
set Output directory = output-resume
set End time = 1.5e-5
PRM
"$MPI" -n 2 "$I/bin/aspect-release" resume.prm > resume.log 2>&1
cat > clean.prm <<'PRM'
include granite_startup.prm
set Output directory = output-clean
set End time = 1.5e-5
PRM
"$MPI" -n 2 "$I/bin/aspect-release" clean.prm > clean.log 2>&1
for f in output-clean/*0002*.csv; do cmp "$f" "output-resume/${f##*/}" || exit 1; done
```

The same resume replay can select `granite_observed.prm`, with a fresh copy of the startup checkpoint under a separate output directory. The workstation commands above also apply to the Stampede3 build after selecting its matching MPI/compiler modules and replacing the local launcher by `ibrun` inside the allocation.


For the transport-off comparison at the second endpoint, copy the old generation to a separate directory and use the original executable with its original FE layout. Keep the old run directory read-only.

```sh
OLD=$ROOT/build-growing-krylov
mkdir "$T/reference"
cp -a "$OLD/verified/granite-auto/output/restart" "$T/reference/"
cp "$OLD/verified/granite-auto/input.prm" "$T/reference/old.prm"
cat >> "$T/reference/old.prm" <<'PRM'
set Resume computation = true
set End time = 1.5e-5
set Output directory = .
PRM
(cd "$T/reference" && "$MPI" -n 2 "$OLD/install/bin/aspect-release" old.prm > old.log 2>&1)
python3 -Bu "$R/granite_startup.py" "$T/reference" output-resume --second-interval
```

### Migration from a native-only granite checkpoint

Generation 01 of the original one-field granite startup (7.5 µs) was copied to a fresh destination. The four-field startup input from the updated archive had SHA-256 `f24820589bbd1273fcd2df688215e612b54863f72c2a524d28b6e2f22f67e2da`. On two MPI ranks, one thread per rank, the installed Release binary (SHA-256 `e81a9c0ab92ec9d401023d6d6377f661591270b0b9e937dbb1ad10d62de8ae20`) exited 1 during checkpoint compatibility validation. The diagnostic reads “Growing fault field count differs from the checkpoint. Start native-only growing cases fresh with the three transported DG stress fields.” No new physical step or CSV appeared. SHA-256 checks passed afterward for the mesh, metadata, serialized state and generation pointer of both the source and the copy.

Run from the checkout root with a fresh destination. The positive same-version continuation is given above.

```sh
ROOT=$PWD
R=$ROOT/refactoring/phase-field-fault/results/fault-parcel
D=$ROOT/build-fault-parcel/final-checkpoint-migration
OLD=$ROOT/build-growing-krylov/verified/granite-auto/output/restart
I=$ROOT/build-fault-parcel/install
MPI=/opt/openmpi/5.0.6/bin/mpiexec
mkdir "$D" && mkdir "$D/output"
unzip -p "$R/example2_granite.zip" example2_granite/granite_startup.prm > "$D/current.prm"
(cd "$OLD" && sha256sum 01/* last_good_checkpoint.txt) > "$D/original.sha256"
cp -a "$OLD" "$D/output/restart"
cd "$D"
cat > migrate.prm <<'PRM'
include current.prm
set Resume computation = true
set Output directory = output
set End time = 1.5e-5
PRM
export OMP_NUM_THREADS=1 DEAL_II_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
rc=0
"$MPI" -n 2 "$I/bin/aspect-release" migrate.prm > migration.log 2>&1 || rc=$?
test "$rc" = 1
tr '\000\n' '  ' < migration.log | tr -s ' ' | grep -Fq 'Growing fault field count differs from the checkpoint. Start native-only growing cases fresh with the three transported DG stress fields.'
(cd "$OLD" && sha256sum -c "$D/original.sha256")
(cd output/restart && sha256sum -c "$D/original.sha256")
test -z "$(find output -name '*.csv' -print -quit)"
```

## Final installed package replay

A second fresh extraction into `build-fault-parcel/qualified-package` used the final installed executable `e81a9c0ab92ec9d401023d6d6377f661591270b0b9e937dbb1ad10d62de8ae20`. Its freshly built compact plugin had SHA-256 `82440cd7557ab3b0718eb0abf4276b0b6ea54960381d27366be580a1772da3f9`. All three decks passed ASPECT validation. The startup and continuation commands above ran on two ranks with one numerical thread each. ASPECT reported 8.15 s elapsed in the startup timing table and 6.69 s in the resumed invocation, including observers. Peak process RSS at the first endpoint was 368,428 and 384,748 KiB. The DG operator took 0.01664 s with zero velocity and 0.02314 s at the first nonzero advance. For each clock the seven keyed history, field and ledger files matched the uninterrupted reference byte for byte.

```sh
# From the final extraction after running startup and the resume.prm above:
for pair in output-granite-startup:0001 output-resume:0002; do
  target=${pair%:*}
  clock=${pair#*:}
  files=("$target"/*-"$clock"*.csv)
  test "${#files[@]}" -eq 7 || exit 1
  for file in "${files[@]}"; do
    cmp "$file" "$ROOT/build-fault-parcel/granite-final/example2_granite/output-clean/${file##*/}" || exit 1
  done
done
```
