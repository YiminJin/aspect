#!/bin/bash
# Run at the checkout root. All writes, including the dispatch, stay in scratch.
set -euo pipefail
export PATH=/opt/openmpi/5.0.6/bin:/opt/gcc/12.4.0/bin:$PATH
export LD_LIBRARY_PATH=/opt/openmpi/5.0.6/lib OMPI_MCA_accelerator=null OMPI_MCA_btl=^smcuda
export ASPECT_SOURCE_DIR=$PWD PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg
export OMP_NUM_THREADS=1 DEAL_II_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1 OMPI_MCA_mpi_yield_when_idle=1
unset ASPECT_GENERATE_REFERENCE_OUTPUT PYTHONPATH
g=$(realpath "$(dirname "$0")")
base=$(dirname "$g")/normal-cut-midpoint-age
w=$(realpath -m "${1:?supply a fresh scratch path}")
y=$(realpath -m "${STAGE12D:-$w/control/simulator}")
export MPLCONFIGDIR=$w/mpl

prepare() {
    mkdir "$w"
    mkdir "$w/measure"
    git status --porcelain -uall > "$w/status"
    git rev-parse HEAD > "$w/head"
    local author=$g/../../stage13b_equilibrium_check.py
    if [[ -f $author ]]; then
        sha256sum "$author"
        python3 "$author" > "$w/supplied.txt"
    fi
}

build() {
    if [[ -z ${STAGE12D:-} ]]; then
        bash "$base/verify.sh" "$w/control" prepare build
    fi
    ln -s "$y/operator" "$w/operator"
    python3 "$g/build.py" "$y" "$w" > "$w/build.log" 2>&1
    cmake -S "$g" -B "$w/build" -DAspect_DIR="$PWD/build-handoff/build" \
        -DCMAKE_CXX_COMPILER=/opt/gcc/12.4.0/bin/g++ -DCMAKE_BUILD_TYPE=Release > "$w/cmake.log" 2>&1
    cmake --build "$w/build" -j1 > "$w/plugin.log" 2>&1
    sha256sum "$w/experiment/aspect-release" "$w/build/libinclined.release.so" "$y/operator/libfracture_rows.release.so"
}

simulate() {
    python3 "$base/run.py" "$w" aligned cut 16 8 4 --steps 2 --save 1
    cmp "$g/data/aligned.txt" "$w/aligned/accepted.txt"
    if [[ -f "$y/history/accepted.txt" ]]; then
        cmp "$y/history/accepted.txt" "$w/aligned/accepted.txt"
    fi
    bash "$g/cases.sh" "$w"
}

review() {
    for script in records compare space reduced; do
        python3 -u "$g/$script.py" "$w"
    done
    python3 "$g/figure.py" "$w/measure"
}

shift
if [[ $# -eq 0 ]]; then
    set -- prepare build simulate review
fi
for stage in "$@"; do
    case "$stage" in
        prepare|build|simulate|review) time "$stage" ;;
        *) exit 2 ;;
    esac
done
