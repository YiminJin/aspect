#!/usr/bin/env bash
# Change only the private time stepping plugin's veto duration.
set -eu
build=$(realpath "$1")
work=$(realpath "$2")
pilot=benchmarks/growing_fault/nodal_friction
mkdir -p "$work/fixture/pilot"
cp "$pilot"/{CMakeLists.txt,operator.cc} "$work/fixture/pilot/"
cp "$pilot/../linear_resistance.cc" "$work/fixture/"
sed 's/repeat_step,this->get_timestep()/repeat_step,.5*this->get_timestep()/' \
  "$pilot/loaded.cc" > "$work/fixture/pilot/loaded.cc"
export OMPI_CXX=/usr/bin/g++
cmake -S "$work/fixture/pilot" -B "$work/short-plugin" -DAspect_DIR="$build"
cmake --build "$work/short-plugin" -j1
