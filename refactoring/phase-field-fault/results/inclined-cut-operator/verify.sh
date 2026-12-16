#!/usr/bin/env bash
# From the checkout root. All outputs, including reference checks, go to scratch.
set -euo pipefail
work=${1:?Supply a fresh absolute scratch directory}
[[ $work = /* ]] || exit 2
d=$PWD/refactoring/phase-field-fault
g=$d/results/inclined-cut-operator
export PATH=/opt/openmpi/5.0.6/bin:/opt/gcc/12.4.0/bin:$PATH
export LD_LIBRARY_PATH=/opt/openmpi/5.0.6/lib:${LD_LIBRARY_PATH:-}
export OMPI_MCA_accelerator=null OMPI_MCA_btl=^smcuda OMPI_MCA_mpi_yield_when_idle=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 DEAL_II_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg MPLCONFIGDIR=$work/mpl ASPECT_SOURCE_DIR=$PWD
unset ASPECT_GENERATE_REFERENCE_OUTPUT

run_group() (
    local group=$1 ranks=$2 destination=${3:-$1}
    mkdir "$work/$destination"
    cd "$work/$destination"
    if [[ $group == aligned ]]; then
        python3 "$g/aligned.py" prepare "$PWD"
    fi
    python3 "$g/cases.py" "$group" > cases
    mpirun --bind-to none -np "$ranks" "$work/build/inclined" cases > timing 2> error
)

if [[ ${2:-run} == run ]]; then
    mkdir "$work"
    mkdir "$work/measure"
    git rev-parse HEAD > "$work/baseline"
    git status --short -uall > "$work/status"
    python3 "$g/geometry.py" > "$work/independent.log"
    if [[ -f "$d/stage13a_oblique_check.py" ]]; then
        python3 "$d/stage13a_oblique_check.py" > "$work/supplied.csv"
    else
        cp "$g/data/supplied.csv" "$work/supplied.csv"
    fi
    cmake -S "$g" -B "$work/build" -DAspect_DIR="${Aspect_DIR:-$PWD/build-handoff/build}" \
        -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_COMPILER=/opt/gcc/12.4.0/bin/g++
    cmake --build "$work/build" -j1
    sha256sum "$work/build/inclined"
    run_group patch 1
    run_group controls 1
    python3 "$g/patch.py" "$work"
    run_group aligned 1
    run_group spatial 1
    run_group mpi 2
    run_group cross 1 upper
    run_group cross 2 cross
    run_group mpi 2 rebuilt
    for kind in rows cuts labels steps fd; do
        for file in "$work"/mpi/*."$kind"; do
            cmp "$file" "$work/rebuilt/${file##*/}"
        done
    done
    for group in time extra labels bounded rotation; do
        run_group "$group" 1
    done
elif [[ $2 == review ]]; then
    python3 "$g/patch.py" "$work"
else
    exit 2
fi
python3 "$g/aligned.py" compare "$work/aligned"
python3 "$g/compare.py" "$work"
python3 "$g/diagnostics.py" "$work"
python3 "$g/figure.py" "$work/measure"
