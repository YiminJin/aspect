#!/bin/bash
# Reuse the Stage 10B box host. Its separate replay must have run first.
set -euo pipefail
here=$(realpath "$(dirname "$0")")
w=$(realpath "$1")
if [[ $2 == build ]]; then
  mkdir "$w/probe"
  cp benchmarks/phase_field_surface_energy/fracture_rows/CMakeLists.txt "$here/probe.cc" "$w/probe/"
  export OMPI_CXX=/usr/bin/g++
  cmake -S "$w/probe" -B "$w/operator" -DAspect_DIR="$PWD/build-handoff/build"
  cmake --build "$w/operator" -j1
  exit
fi
for cells in 12 24 48; do
  for ranks in 1 2; do
    target="$w/columns-$cells-$ranks"
    mkdir "$target"
    sed -e "s|^set Additional shared libraries = .*/operator|set Additional shared libraries = $w/operator|" -e 's/entry probe/column probe/' \
        -e 's/X extent = 2.25/X extent = 1.5/' -e 's/Y extent = 1/Y extent = .8/' \
        -e "s/X repetitions = 9/X repetitions = $cells/" \
        "$w/old/replay-9-1/section.prm" > "$target/section.prm"
    (cd "$target" && mpirun -np "$ranks" "$w/aspect-release" section.prm > run.log 2>&1)
  done
done
