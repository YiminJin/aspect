#!/usr/bin/env bash
# From the source root, supply a matched Release build and a fresh run directory.
set -eu
sdk=$(realpath "$1")
out=$(realpath -m "$2")
mkdir "$out"
export ASPECT_SOURCE_DIR=$PWD OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 DEAL_II_NUM_THREADS=1 MKL_NUM_THREADS=1
exe=$sdk/aspect-release
pilot=benchmarks/growing_fault/nodal_friction
plugin=$sdk/pilot/libnodal_pilot.release.so
age=benchmarks/fixed_fault/midpoint_age
patch=$sdk/patch/libmature_age_patch.release.so

"$exe" --test "Fault Newton*" > "$out/driver.log" 2>&1
"$exe" --test > "$out/unit.log" 2>&1
for ranks in 1 2; do
  for sense in 1 -1; do
    case_dir=$out/signed-$sense-r$ranks
    python3 -B "$pilot/run.py" "$exe" "$plugin" "$case_dir" --mode signed-rsf --sense "$sense" \
      --speed 0 --duration .01 --cells 64 --order 6 --ranks "$ranks"
    comparison=()
    if [[ $ranks == 2 ]]; then comparison=(--compare "$out/signed-$sense-r1"); fi
    python3 -B "$pilot/check_finite_slip.py" "$case_dir" 0 "$case_dir/check" --rsf --sense "$sense" "${comparison[@]}"
  done
  for solver in direct 'distributed Krylov'; do
    python3 -B "$pilot/run.py" "$exe" "$plugin" "$out/small-${solver%% *}-r$ranks" --mode signed-rsf \
      --speed 0 --cells 16 --solver "$solver" --ranks "$ranks"
  done
done
python3 -B "$age/run.py" "$exe" "$patch" "$out/midpoint-h5" --dt 5
python3 -B "$age/run.py" "$exe" "$patch" "$out/midpoint-picard" --dt 5 --picard
python3 -B refactoring/phase-field-fault/results/solver-ownership/check_history.py \
  "$sdk" "$sdk/ctest" "$out/signed-1-r1/case.prm" "$out/history"
checkpoint=${3:-$out/history/signed-continuous/output/restart/02}
python3 -B "$pilot/check_resistance.py" "$exe" "$out/signed-1-r1/case.prm" "$out/publication" --checkpoint "$checkpoint"

# Stop a two-correction solve after one correction. Initialization can publish,
# but the failed positive-duration solve must leave no accepted records.
failed=$out/exhausted
mkdir "$failed"
cat > "$failed/case.prm" <<EOF
include $out/small-distributed-r1/case.prm
set Output directory = $failed/output
set Max nonlinear iterations = 1
EOF
if "$exe" "$failed/case.prm" > "$failed/log" 2>&1; then
  echo "The correction budget should have been exhausted." >&2
  exit 1
fi
grep -q 'Midpoint iteration 1' "$failed/log"
grep -q 'failed to converge' "$failed/log"
for name in fields-0000-r0.csv points-0000-r0.csv; do
  cmp "$failed/output/$name" "$out/small-distributed-r1/output/$name"
done
for name in nodes-1.csv ages-1.csv balance-0001.csv fields-0001-r0.csv points-0001-r0.csv returned-1-0.csv; do
  test ! -e "$failed/output/$name"
done

# The late accelerating step needs four corrections at 5 s. Use ASPECT's
# normal failure handling to repeat it, then run the accepted durations cleanly.
for mode in retry clean; do
  case_dir=$out/patch-$mode
  mkdir "$case_dir"
  duration=5
  if [[ $mode == clean ]]; then duration='if(time<55,5,2.5)'; fi
  cat > "$case_dir/case.prm" <<EOF
include $out/midpoint-h5/case.prm
set Output directory = $case_dir/output
set Max nonlinear iterations = 3
set Nonlinear solver failure strategy = cut timestep size
subsection Time stepping
  subsection Function
    set Function expression = $duration
  end
end
EOF
  "$exe" "$case_dir/case.prm" > "$case_dir/log" 2>&1
done
test "$(grep -c 'Repeating the current time step' "$out/patch-retry/log")" = 1
test "$(grep -c 'Repeating the current time step' "$out/patch-clean/log")" = 0
cmp "$out/patch-retry/output/age-patch.csv" "$out/patch-clean/output/age-patch.csv"
