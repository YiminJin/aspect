#!/bin/bash
set -eu
g=$(realpath "$(dirname "$0")")
w=$(realpath "$1")
mkdir "$w/probe"
cp benchmarks/phase_field_surface_energy/fracture_rows/CMakeLists.txt "$w/probe/"
cat "$g/../nonuniform-normal-cuts/fixture.cc" "$g/controller.cc" > "$w/probe/probe.cc"
export OMPI_CXX=/usr/bin/g++
cmake -S "$w/probe" -B "$w/operator" -DAspect_DIR="$PWD/build-handoff/build"
cmake --build "$w/operator" -j1
