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
r=$(mktemp -d "$PWD/build-16b-XXXXXXXX")
echo "Scratch directory $r"
export MPLCONFIGDIR=$r/mpl
mkdir "$r"/{tests,controls,pilot,logs,data,exact}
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

a=$(realpath "$t/../first-coupled-damage-increment")
companion=refactoring/phase-field-fault/stage16b_pilot.py
if [[ -f $companion ]]; then
    for effect in .0137 .009; do
        python3 "$companion" --a "$effect" --parts 64 >"$r/pilot/$effect.log"
    done
fi
(cd "$r/tests" && "$b/aspect-release" --test >test.log && tail -4 test.log)
python3 "$f/run.py" "$r" fixtures
ln -s "$b" "$r/controls/build"
ln -s "$r/input" "$r/controls/input"
ln -s "$r/input" "$r/exact/input"
plugin "$f" "$r/controls/plugin" section_strip
python3 "$f/run.py" "$r/controls" frozen --end .0625 --split 16
python3 "$f/run.py" "$r/controls" fine --end .0625 --split 16 --nx 16 --n 8
plugin "$a" "$r/plugin" first_damage
python3 "$a/run.py" "$r" regression 8 --groups strength weak --parts 1 8
plugin "$t" "$r/cpp" finite_slip
for n in 8 16; do
    for law in strength weak; do
        python3 "$t/run.py" "$r" inputs "$n" "$law"
    done
done
python3 "$t/check_inputs.py" "$r"

# At most four workers, each using one numerical thread.
reference_path() {
    python3 -u "$t/mixed_path.py" "$r" "$1" "$2" >"$r/logs/$1-$2"
    python3 "$t/measure.py" "$r" "$1" "$2"
}
checkpoints() {
    python3 "$t/run.py" "$r" brackets "$1" "$2" events --restart main
    python3 "$t/driver_checks.py" "$r" "$1" "$2"
}
for n in 8 16; do
    workers=()
    for law in strength weak; do
        reference_path "$n" "$law" &
        workers+=("$!")
        python3 "$t/run.py" "$r" main "$n" "$law" 32 &
        workers+=("$!")
    done
    failed=0
    for pid in "${workers[@]}"; do
        wait "$pid" || failed=1
    done
    if [[ $failed != 0 ]]; then
        exit 1
    fi
    checkpoints "$n" strength &
    pid=$!
    checkpoints "$n" weak
    wait "$pid"
done
python3 -u "$t/mixed_path.py" "$r/exact" 8 weak --pre 1 --parts 32 --exact >"$r/logs/exact"
python3 "$t/check_factor.py" "$r"
python3 "$t/check_row.py" "$r"
python3 "$t/tables.py" "$r"
python3 "$t/figure.py" "$r"
echo "Verified $r"
