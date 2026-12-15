#!/bin/bash
set -euo pipefail
here=$(realpath "$(dirname "$0")")
w=$(realpath "$1")
if [[ $2 == build ]]; then
  mkdir -p "$w/plugin"
  cp benchmarks/phase_field_surface_energy/fracture_rows/CMakeLists.txt "$here"/{probe.cc,cuts.h} "$w/plugin/"
  if [[ ${3:-} == first ]]; then
    sed -i 's/8.e-16\*std::abs(load)/5.e-15*std::abs(load)/' "$w/plugin/probe.cc"
    sed -i -e 's/std::array<long double,5> local {}/std::array<double,5> local {}/' -e 's/std::array<long double,5> local{}/std::array<double,5> local{}/' "$w/plugin/cuts.h"
  fi
  if [[ -f $here/cancellation.h ]]; then
    cp "$here/cancellation.h" "$w/plugin/"
    echo 'add_definitions(-DCANCELLATION)' >> "$w/plugin/CMakeLists.txt"
  fi
  export OMPI_CXX=/usr/bin/g++
  cmake -S "$w/plugin" -B "$w/plugin-build" -DAspect_DIR="$PWD/build-handoff/build"
  cmake --build "$w/plugin-build" -j1
  exit
fi
n=$3
ranks=$4
case=$w/$2-$n-$ranks
mkdir "$case"
if [[ $2 == sequence ]]; then
  cp "$w/sequence" "$case/queries"
  touch "$case/sequence"
  if [[ -f $w/between ]]; then touch "$case/between"; fi
elif [[ $2 == receivers ]]; then
  cp "$w/receivers-$n" "$case/queries"
elif [[ $2 == cuts ]]; then
  cp "$w/queries-$n" "$case/queries"
else
  touch "$case/cancellation"
fi
sed -e "s|^set Additional shared libraries = .*/operator|set Additional shared libraries = $w/plugin-build|" \
    -e 's/entry probe/section experiment/' -e 's/X extent = 2.25/X extent = 2/' -e 's/Y extent = 1/Y extent = 2/' \
    -e "s/X repetitions = 9/X repetitions = $n/" -e "s/Y repetitions = 4/Y repetitions = $n/" \
    "$w/10d/old/replay-9-1/section.prm" > "$case/section.prm"
cd "$case"
mpirun -np "$ranks" "$w/combined/aspect-release" section.prm > run.log 2>&1
