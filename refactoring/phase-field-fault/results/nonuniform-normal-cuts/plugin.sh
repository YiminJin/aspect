#!/bin/bash
set -eu
g=$(realpath "$(dirname "$0")")
w=$(realpath "$1")
mkdir -p "$w/probe"
cp benchmarks/phase_field_surface_energy/fracture_rows/CMakeLists.txt "$w/probe/"
cp "$g/fixture.cc" "$w/probe/probe.cc"
# Reuse the existing forced retry signal. The private controller discards
# the first completed full step and halves the duration.
sed -n '/^#include <aspect\/time_stepping\/interface.h>/,$p' benchmarks/growing_fault/nodal_friction/loaded.cc |
  sed 's/RepeatNodalStep/RepeatBandStep/g;s/repeat nodal step/repeat band step/g;s/return \.01;/return .25;/;s/this->get_timestep()};/this->get_timestep()\/2.};/;s/identical duration/half duration/' >> "$w/probe/probe.cc"
export OMPI_CXX=/usr/bin/g++
cmake -S "$w/probe" -B "$w/operator" -DAspect_DIR="$PWD/build-handoff/build"
cmake --build "$w/operator" -j1
