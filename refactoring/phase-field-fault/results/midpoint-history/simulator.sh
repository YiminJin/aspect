#!/bin/bash
# Use the existing private plugin CMake recipe. Neither pilot nor SDK is rebuilt.
set -eu
here=$(realpath "$(dirname "$0")")
w=$(realpath "$1")
if [[ $2 == build ]]; then
  mkdir "$w/probe"
  cp benchmarks/phase_field_surface_energy/fracture_rows/CMakeLists.txt "$here/frozen.cc" "$w/probe/"
  mv "$w/probe/frozen.cc" "$w/probe/probe.cc"
  export OMPI_CXX=/usr/bin/g++
  cmake -S "$w/probe" -B "$w/operator" -DAspect_DIR="$PWD/build-handoff/build"
  cmake --build "$w/operator" -j1
  exit
fi
target="$w/$2"
mkdir "$target"
cp "$w"/{side,parent}.txt "$target/"
cat > "$target/hold.prm" <<EOF
include $PWD/benchmarks/growing_fault/nodal_friction/base.prm
set Additional shared libraries = $PWD/build-handoff/final/pilot/libnodal_pilot.release.so, $w/operator/libfracture_rows.release.so
set Output directory = output
set End time = .5
subsection Checkpointing
 set Steps between checkpoint = 1
end
subsection Solver parameters
 set Growing fault linear solver = ${3:-direct}
end
set Maximum first time step = .25
set Maximum time step = .25
subsection Geometry model
 subsection Box
  set X extent = .015625
  set Y extent = .5
  set X repetitions = 2
  set Y repetitions = 256
 end
end
subsection Phase field
 set Length scale = .03125
 set Fracture energy = 1
end
subsection Material model
 set Model name = history hold
 subsection Phase field fault
  set Cell quadrature order = 8
  set Dashpot impedance = 0
  set Viscosity = 1e100
 end
end
subsection Boundary velocity model
 set Prescribed velocity boundary indicators = left:section side trace, right:section side trace, bottom:section side trace, top:section side trace
end
subsection Postprocess
 set List of postprocessors =
end
EOF
if [[ $2 == signed ]]; then
  cat >> "$target/hold.prm" <<EOF
set End time = .25
subsection Material model
 subsection Phase field fault
  set Friction normal stress = prescribed constant
  set Resistance law = signed curve rate and state
  set Reference friction coefficient = .06
  set Evolution effect = .01
  set Reference speed = .0001
  set Slip distance = .001
  set Radiation damping = 0
  set Initial age = $(cat "$w/age.txt")
 end
end
EOF
fi
if [[ $2 == resumed ]]; then
  mkdir -p "$target/output/restart"
  cp -r "$w/twin/output/restart/02" "$target/output/restart/"
  cat >> "$target/hold.prm" <<EOF
set Resume computation = true
subsection Checkpointing
  set Resume checkpoint = 2
end
EOF
fi
(cd "$target" && mpirun -np 1 "$w/../aspect-release" hold.prm > run.log 2>&1)
