#!/usr/bin/env bash
# From the checkout root. The optional argument is a matching Release build.
set -euo pipefail
export PATH=/opt/openmpi/5.0.6/bin:/opt/gcc/12.4.0/bin:$PATH
export LD_LIBRARY_PATH=/opt/openmpi/5.0.6/lib OMPI_MCA_accelerator=null
export OMPI_MCA_btl=self,tcp OMPI_MCA_mpi_yield_when_idle=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 DEAL_II_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg ASPECT_SOURCE_DIR=$PWD
unset PYTHONPATH ASPECT_GENERATE_REFERENCE_OUTPUT
t=$(realpath "$(dirname "$0")")
f=$(realpath "$t/../overnight-matched-sliding")
r=$(mktemp -d "$PWD/build-16a-XXXXXXXX")
echo "Scratch directory $r"
export MPLCONFIGDIR=$r/mpl
mkdir "$r"/{tests,controls,pilot,sweep,jobs}
if [[ $# == 0 ]]; then
    b=$r/build
    cmake -S . -B "$b" -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_COMPILER=/opt/gcc/12.4.0/bin/g++ \
        -DDEAL_II_DIR=/opt/dealii/9.6-local -DCMAKE_CXX_STANDARD_LIBRARIES=/opt/openmpi/5.0.6/lib/libmpi.so \
        -DASPECT_ADDITIONAL_CXX_FLAGS="-O1 -fno-unroll-loops -fno-unroll-all-loops" \
        -DASPECT_UNITY_BUILD=ON -DASPECT_PRECOMPILE_HEADERS=ON
    cmake --build "$b" --target aspect -j2
else
    b=$(realpath "$1")
fi

plugin() {
    cmake -S "$1" -B "$2" -DAspect_DIR="$b" -DCMAKE_CXX_COMPILER=/opt/gcc/12.4.0/bin/g++ -DCMAKE_BUILD_TYPE=Release
    cmake --build "$2" --target "$3" -j1
}

companion=refactoring/phase-field-fault/stage16a_locked.py
if [[ -f $companion ]]; then
    python3 "$companion" >"$r/pilot/start.log"
    python3 "$companion" --parts 4 >"$r/pilot/four.log"
    python3 "$companion" --nx 16 --normal 8 --plot "$r/pilot/check.png" >"$r/pilot/fine.log"
fi
(cd "$r/tests" && "$b/aspect-release" --test >test.log && tail -4 test.log)
python3 "$f/run.py" "$r" fixtures
ln -s "$b" "$r/controls/build"
ln -s "$r/input" "$r/controls/input"
ln -s "$r/input" "$r/sweep/input"
plugin "$f" "$r/controls/plugin" section_strip
python3 "$f/run.py" "$r/controls" frozen --end .0625 --split 16
python3 "$f/run.py" "$r/controls" fine --end .0625 --split 16 --nx 16 --n 8
python3 "$f/run.py" "$r/controls" held --end .0625 --split 16 --hold

plugin "$t" "$r/plugin" first_damage
# Each child uses one numerical thread. Keep a failed worker's evidence.
(
    for n in 8 16; do
        python3 -u "$t/damage_reference.py" "$r/sweep" "$n" >"$r/sweep$n.log"
    done
) &
ref=$!
python3 "$t/run.py" "$r" jobs 8 &
small=$!
python3 "$t/run.py" "$r" jobs 16 --groups strength &
large=$!
python3 "$t/run.py" "$r" jobs 16 --groups hold hold_strength weak &
weak=$!
failed=0
for pid in "$ref" "$small" "$large" "$weak"; do
    wait "$pid" || failed=1
done
if [[ $failed != 0 ]]; then
    exit 1
fi
python3 "$t/verify.py" "$r" "$r/data"
python3 "$t/figure.py" "$r/data" "$r/first-increment.png"
echo "Verified $r"
