#!/bin/bash
set -eu
here=$(realpath "$(dirname "$0")")
w=$(realpath "$1")
src=benchmarks/phase_field_surface_energy/fracture_rows
mkdir "$w/seed-plugin"
cp "$src/CMakeLists.txt" "$w/seed-plugin"
sed -e '1a #include <aspect/phase_field/degradation.h>' \
    -e "/if (law == model.geometry.name())/{n;r $here/replay.inc
    }" "$src/probe.cc" > "$w/seed-plugin/probe.cc"
export OMPI_CXX=/usr/bin/g++
cmake -S "$w/seed-plugin" -B "$w/seed-build" -DAspect_DIR="$PWD/build-handoff/build"
cmake --build "$w/seed-build" -j1
