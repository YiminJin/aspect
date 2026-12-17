#!/usr/bin/env bash
# Run at the checkout root. Use the complete Stage 16B scratch directory.
set -euo pipefail
export PATH=/opt/openmpi/5.0.6/bin:/opt/gcc/12.4.0/bin:$PATH
export LD_LIBRARY_PATH=/opt/openmpi/5.0.6/lib OMPI_MCA_accelerator=null
export OMPI_MCA_btl=self,tcp OMPI_MCA_mpi_yield_when_idle=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 DEAL_II_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg ASPECT_SOURCE_DIR=$PWD
unset PYTHONPATH ASPECT_GENERATE_REFERENCE_OUTPUT
t=$(realpath "$(dirname "$0")")
b=$(realpath "$t/../first-finite-slip-damage")
base=$(realpath "$1")
build=$(realpath "$base/controls/build")
r=$(mktemp -d "$PWD/build-16cd-XXXXXXXX")
echo "Scratch directory $r"
export MPLCONFIGDIR=$r/mpl
mkdir "$r"/{logs,tests,data}
(cd "$r/tests" && "$build/aspect-release" --test >tests.log && tail -4 tests.log)
bash "$t/history.sh" "$base" "$r" "$t"
cmake -S "$b" -B "$r/cpp" -DAspect_DIR="$build" -DCMAKE_CXX_COMPILER=/opt/gcc/12.4.0/bin/g++ -DCMAKE_BUILD_TYPE=Release
cmake --build "$r/cpp" -j1
python3 "$t/parents.py" "$r"
python3 "$t/trials.py" "$r"
python3 "$t/roundoff.py" "$r"

reference() {
    local n=$1 law=$2 i
    for i in 1 2 4; do
        python3 -u "$t/resolve.py" "$r" "$n" "$law" "$i" >"$r/logs/$n-$law-r$i"
        python3 "$t/rows.py" "$r" "$n" "$law" "r$i"
        python3 "$t/observe.py" "$r" "$n" "$law" "$i"
    done
    python3 "$t/subdivide.py" "$r" "$n" "$law"
}
driver() {
    local n=$1 law=$2
    python3 "$t/native.py" "$r" "$n" "$law" ramp restart-ramp
    python3 "$t/match.py" "$r" "$n" "$law" ramp
    if [[ "$n" == 8 ]]; then
        python3 "$t/native.py" "$r" "$n" "$law" controls-ramp
        python3 "$t/match.py" "$r" "$n" "$law" controls-ramp
    fi
}

# Reproduce the economical grid first. No driver reads a mixed field.
for n in 8 16; do
    for action in reference driver; do
        "$action" "$n" weak &
        pid=$!
        "$action" "$n" strength
        wait "$pid"
    done
done
ln -s "$r/ramp" "$r/inputs"
python3 "$t/roundoff.py" "$r" coarse
python3 "$b/check_inputs.py" "$r"
python3 "$t/review_tables.py" "$r" "$r/data"
python3 "$t/figure.py" "$r/data"
echo "Verified $r"
