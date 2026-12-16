#!/usr/bin/env bash
# From the checkout root. Optional first argument is a previously verified
# 626901131 stationary_cuts plugin directory, with its serial and MPI runs.
set -euo pipefail
export PATH=/opt/openmpi/5.0.6/bin:/opt/gcc/12.4.0/bin:$PATH
export LD_LIBRARY_PATH=/opt/openmpi/5.0.6/lib OMPI_MCA_accelerator=null
export OMPI_MCA_btl=self,tcp OMPI_MCA_mpi_yield_when_idle=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 DEAL_II_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg ASPECT_SOURCE_DIR=$PWD
unset PYTHONPATH ASPECT_GENERATE_REFERENCE_OUTPUT
t=$(realpath "$(dirname "$0")")
e=$(realpath "$t/../matched-stationary-transfer")
d=refactoring/phase-field-fault
f=benchmarks/growing_fault/stationary_cuts
r=$(mktemp -d "$PWD/build-15f-XXXXXXXX")
echo "Scratch directory $r"
export MPLCONFIGDIR=$r/mpl
mkdir "$r"/{data,tests,invariant,controls}

build_aspect() {
    cmake -S "$1" -B "$2" -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_COMPILER=/opt/gcc/12.4.0/bin/g++ \
        -DDEAL_II_DIR=/opt/dealii/9.6-local -DCMAKE_CXX_STANDARD_LIBRARIES=/opt/openmpi/5.0.6/lib/libmpi.so \
        -DASPECT_ADDITIONAL_CXX_FLAGS="-O1 -fno-unroll-loops -fno-unroll-all-loops" \
        -DASPECT_UNITY_BUILD=ON -DASPECT_PRECOMPILE_HEADERS=ON -DCMAKE_EXPORT_COMPILE_COMMANDS=ON
    cmake --build "$2" --target aspect -j2
}

plugin() {
    cmake -S "$1" -B "$2" -DAspect_DIR="$3" -DCMAKE_CXX_COMPILER=/opt/gcc/12.4.0/bin/g++ -DCMAKE_BUILD_TYPE=Release
    cmake --build "$2" -j1
}

case15() {
    python3 "$t/run.py" "$r" "$@"
}

# Independent inputs. The two supplied pilots are optional comparisons.
if [[ -f $d/stage15e_reversal.py ]]; then
    python3 "$d/stage15e_reversal.py" > "$r/reversal.log"
fi
if [[ -f $d/stage15f_strip.py ]]; then
    python3 "$d/stage15f_strip.py" > "$r/strip.log"
    python3 "$d/stage15f_strip.py" --nx 16 --n 8 --splits 16 > "$r/strip16.log"
fi
case15 fixtures
python3 "$t/mixed.py" "$r/input" "$r/data"

build_aspect . "$r/build"
plugin "$t" "$r/plugin" "$r/build"
exe=$r/build/aspect-release
(cd "$r/tests" && "$exe" --test > test.log && tail -4 test.log)
mkdir "$r/time"
ln -s "$r/plugin/libsection_return.release.so" "$r/time"
sed 's/libsection_check/libsection_return/;s/invariant section check/section return/' "$e/probe.prm" > "$r/time/time.prm"
(cd "$r/time" && "$exe" time.prm > run.log)
python3 "$t/reversal.py" "$r"

ln -s "$r/build" "$r/invariant/build"
python3 "$e/fixtures.py" "$r/invariant/input"
plugin "$e" "$r/invariant/probe" "$r/build"
bash "$e/linked.sh" "$r/invariant" "$r/invariant/runs"
python3 "$e/check.py" "$r/invariant/input" "$r/invariant/runs" "$r/invariant/tables"

# Only this sharp regression uses the previous build and checkpoint.
ln -s "$r/build" "$r/controls/build"
if [[ $# == 1 ]]; then
    ln -s "$(realpath "$1")" "$r/controls/reviewed"
else
    mkdir "$r/source"
    git archive 626901131cf05f00be1ee7b8bbdce001520a78aa | tar -x -C "$r/source"
    build_aspect "$r/source" "$r/review"
    plugin "$r/source/$f" "$r/controls/reviewed" "$r/review"
    (cd "$r/controls/reviewed" && bash "$e/exports.sh" "$r/review/aspect-release" &&
        bash "$e/sharp.sh" "$r/review/aspect-release")
fi
plugin "$f" "$r/controls/plugin" "$r/build"
python3 "$e/guards.py" "$r/controls"
(cd "$r/controls/plugin" && bash "$e/exports.sh" "$exe" && bash "$e/sharp.sh" "$exe" "$r/controls/reviewed")
python3 "$e/compare_sharp.py" "$r/controls" "$r/data"

case15 hold --hold --end 1
case15 fineHold --nx 16 --n 8 --hold --end 1
case15 coarse4 --save
case15 coarse8 --split 8
case15 coarse16 --split 16
case15 fine16 --nx 16 --n 8 --split 16 --save
case15 weak4 --a .009 --save
case15 weak8 --a .009 --split 8
case15 weak16 --a .009 --split 16
case15 weakFine --nx 16 --n 8 --split 16 --a .009 --save
case15 clean --end 7 --clean
case15 retry --end 7 --retry
case15 resumed --ranks 2 --restart coarse4
for control in phase previous rule; do
    case15 "altered-$control" --invalid "$control" --restart coarse4
done
for control in rule weights order missing calibration geometry; do
    case15 "bad-$control" --invalid "$control"
done
case15 bad-bound --invalid bound --a .009
case15 short --split 1 --a .009 --end 9 --exports
case15 flagged --split 1 --a .009 --end 9 --split-after 7
python3 "$t/verify_strip.py" "$r"
python3 "$t/figures.py" "$r"
git diff --check 626901131
