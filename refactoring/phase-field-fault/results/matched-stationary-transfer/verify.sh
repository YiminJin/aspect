#!/usr/bin/env bash
# From the worktree root. Keep the original build, candidate and all run
# directories separate. No changes to pre-existing outputs.
set -euo pipefail
export PATH=/opt/openmpi/5.0.6/bin:/opt/gcc/12.4.0/bin:$PATH
export LD_LIBRARY_PATH=/opt/openmpi/5.0.6/lib
export OMPI_MCA_accelerator=null OMPI_MCA_btl=self,tcp OMPI_MCA_mpi_yield_when_idle=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 DEAL_II_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg ASPECT_SOURCE_DIR=$PWD
unset PYTHONPATH ASPECT_GENERATE_REFERENCE_OUTPUT
t=$(realpath "$(dirname "$0")")
f=benchmarks/growing_fault/stationary_cuts
d=refactoring/phase-field-fault
r=$(mktemp -d "$PWD/build-15e-XXXXXXXX")
echo "Scratch directory $r"
export MPLCONFIGDIR=$r/mpl

build_aspect() {
    cmake -S "$1" -B "$2" -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_COMPILER=/opt/gcc/12.4.0/bin/g++ \
        -DDEAL_II_DIR=/opt/dealii/9.6-local -DCMAKE_CXX_STANDARD_LIBRARIES=/opt/openmpi/5.0.6/lib/libmpi.so \
        -DASPECT_ADDITIONAL_CXX_FLAGS="-O1 -fno-unroll-loops -fno-unroll-all-loops" \
        -DASPECT_UNITY_BUILD=ON -DASPECT_PRECOMPILE_HEADERS=ON -DCMAKE_EXPORT_COMPILE_COMMANDS=ON
    cmake --build "$2" --target aspect -j2
}
build_plugin() {
    cmake -S "$1" -B "$2" -DAspect_DIR="$3" \
        -DCMAKE_CXX_COMPILER=/opt/gcc/12.4.0/bin/g++ -DCMAKE_BUILD_TYPE=Release
    cmake --build "$2" -j1
}

if [[ -f $d/stage15d_transfer_check.py ]]; then
    python3 "$d/stage15d_transfer_check.py" > "$r/pilot.log"
fi
python3 "$t/fixtures.py" "$r/input"
python3 "$t/wall_solution.py" "$r/input"
mkdir "$r/source"
git archive 5cd784c072d26ff48333c075b2e5e03ad8f18a01 | tar -x -C "$r/source"
build_aspect "$r/source" "$r/review"
build_plugin "$r/source/$f" "$r/reviewed" "$r/review"
(cd "$r/reviewed" && bash "$t/exports.sh" "$r/review/aspect-release" && bash "$t/sharp.sh" "$r/review/aspect-release")

build_aspect . "$r/build"
build_plugin "$t" "$r/probe" "$r/build"
build_plugin "$f" "$r/plugin" "$r/build"
mkdir "$r/tests"
(cd "$r/tests" && "$r/build/aspect-release" --test > test.log && tail -4 test.log)
python3 "$t/guards.py" "$r"
bash "$t/linked.sh" "$r" "$r/final"
python3 "$t/check.py" "$r/input" "$r/final" "$r/data"
(cd "$r/plugin" && bash "$t/exports.sh" "$r/build/aspect-release" && \
    bash "$t/sharp.sh" "$r/build/aspect-release" "$r/reviewed")
python3 "$t/compare_sharp.py" "$r" "$r/data"
python3 "$t/figure.py" "$r"
git diff --check 5cd784c07
