#!/bin/bash
# Use the existing private plugin CMake recipe. Neither pilot nor SDK is rebuilt.
set -eu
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
for ranks in 1 2; do
  target="$w/replay-$ranks"
  mkdir "$target"
  cp "$w/states.txt" "$target/"
  cat > "$target/section.prm" <<EOF
set Dimension = 2
set Use years instead of seconds = false
subsection Boundary velocity model
  set Zero velocity boundary indicators = left, right, bottom, top
end
subsection Gravity model
  set Model name = vertical
  subsection Vertical
    set Magnitude = 0
  end
end
subsection Mesh refinement
  set Time steps between mesh refinement = 0
  set Initial global refinement = 0
  set Initial adaptive refinement = 0
end
subsection Discretization
  set Composition polynomial degree = 2
  set Use discontinuous composition discretization = true
end
set Additional shared libraries = $w/operator/libfracture_rows.release.so
set Output directory = output
set End time = 0
set Nonlinear solver scheme = single Advection, single Stokes
subsection Compositional fields
  set Number of fields = 1
  set Names of fields = phase_field
  set Types of fields = phase field
  set Compositional field methods = explicit DG SSPRK3
end
subsection Material model
  set Model name = simple
end
subsection Geometry model
  set Model name = box
  subsection Box
    set X extent = .25
    set Y extent = .25
    set X repetitions = 8
    set Y repetitions = 128
  end
end
subsection Phase field
  set Crack geometry = AT1
  set Phase composition = phase_field
  set Fracture energy = 1
  set Length scale = .03125
end
subsection Postprocess
  set List of postprocessors = section probe
end
EOF
  (cd "$target" && mpirun -np "$ranks" "$w/aspect-release" section.prm > run.log 2>&1)
done
