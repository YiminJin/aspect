#!/bin/bash
set -eu
export OMPI_CXX=/usr/bin/g++
src=$2/provider
mkdir -p "$src"
cp benchmarks/growing_fault/nodal_friction/{CMakeLists.txt,*.cc} "$src/"
cp benchmarks/growing_fault/linear_resistance.cc "$2/"
sed -i -e '/MaterialFaultTrace<2> curve;/i\        // Test-only material motion.' \
       -e '/MaterialFaultTrace<2> curve;/r '"$(dirname "$0")/curves.inc" \
       -e 's/Point<2>(2\.,1\.),vertices/Point<2>(3.,1.),vertices/' "$src/loaded.cc"
cmake -S "$src" -B "$2/pilot" -DAspect_DIR="$1"
cmake --build "$2/pilot" -j2
