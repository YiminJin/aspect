#!/usr/bin/env bash
set -eu
# Run from the source root with the matched Stage 3 build and thread environment.
g=$(realpath "$(dirname "$0")")
e=$(dirname "$g")
one=$e/transverse-mechanics
two=$e/stationary-sections
three=$e/moving-profiles
hand=$e/phase-handoff-and-history
w=$(realpath "$1")
b=$PWD/build-handoff/build
sdk=$PWD/build-handoff/final
p=benchmarks/growing_fault/nodal_friction
export PYTHONPATH=$g:$two:$one

python3 -B "$one/section.py" "$w/sections.csv" > "$w/exact.log"
cmp "$one/sections.csv" "$w/sections.csv"
python3 -Bu "$one/check.py" "$w/first" --probe "$PWD/build-transverse/first/probe" > "$w/stage1.log" 2>&1
python3 -B "$two/checks.py" "$w/patch"
bash "$three/production/regress.sh" "$w" > "$w/regress.log" 2>&1
tail -6 "$w/regress.log"

bash "$three/production/controls.sh" "$sdk" "$w/prod" > "$w/controls.log" 2>&1
tail -6 "$w/controls.log"
cat "$w/prod/sharp/check-status"

python3 -Bu "$e/solver-ownership/check_history.py" "$sdk" "$sdk/ctest" "$w/prod/plus/case.prm" "$w/baseline" > "$w/baseline.log" 2>&1
tail -6 "$w/baseline.log"

python3 -B "$g/link.py" "$b" "$w/final" > "$w/final.log" 2>&1

for n in 1 2; do
  (cd "$w/final" && mpirun -np "$n" ./aspect-release --test '*cohesive*,*mature*,*signed*' > "unit-$n.log" 2>&1)
  grep "All tests passed" "$w/final/unit-$n.log"
done
"$w/final/aspect-release" --test > "$w/final/unit.log" 2>&1
tail -4 "$w/final/unit.log"
for dir in pilot phase section picard ridge hanging patch ctest; do ln -s "$sdk/$dir" "$w/final/$dir"; done
python3 -Bu "$e/solver-ownership/check_history.py" "$w/final" "$sdk/ctest" "$w/prod/plus/case.prm" "$w/candidate" > "$w/candidate.log" 2>&1
python3 -B "$e/solver-ownership/compare.py" "$w/baseline" "$w/candidate"
python3 -Bu "$hand/phase/check.py" "$w/final" "$w/phase-cases" --baseline "$sdk/phase-cases" > "$w/phase.log" 2>&1
tail -3 "$w/phase.log"

mkdir -p "$w/checks"
sed -e 's|^exe=.*|exe=$w/../final/aspect-release|' -e '/^replay=/,/^cmp .*production.csv/d' "$three/production/regress.sh" > "$w/recheck.sh"
bash "$w/recheck.sh" "$w/checks"
tail -9 "$w/checks/scope.log"

out=$w/final
dest=$w/controls
prefix=$dest/prefix
exe=$out/aspect-release
probe=$sdk/section/libmature_newton_probe.release.so
layered=$sdk/ctest/liblayered_moving_fault.release.so
retry=$sdk/ctest/libfixed_fault.release.so
pressure=$sdk/ridge/libphase_ridge.release.so
fixed=benchmarks/fixed_fault
mkdir -p "$prefix/bin"
ln -s "$exe" "$prefix/bin/aspect-release"
ln -s "$PWD/benchmarks" "$prefix/benchmarks"
run_check() {
  local name=$1
  shift
  python3 -Bu "$@" > "$dest/$name.log" 2>&1 || { tail -6 "$dest/$name.log"; exit 1; }
  echo "passed $name"
}
run_check newton "$fixed/coupled_newton/check.py" "$prefix" "$probe" "$layered" "$retry" "$dest/newton"
run_check hanging "$fixed/midpoint_patch/check.py" "$exe" "$out/hanging/libmature_midpoint_patch.release.so" "$dest/patch"
run_check stage "$fixed/phase_ridge/check_stage_pressure.py" "$exe" "$pressure" "$retry" "$dest/stage"
run_check closure "$fixed/phase_ridge/check_pressure.py" "$exe" "$pressure" "$dest/closure" --lifecycle
