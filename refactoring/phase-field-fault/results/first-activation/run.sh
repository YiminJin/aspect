#!/bin/bash
set -eu
here=$(realpath "$(dirname "$0")")
w=$(realpath "$1")
pilot=$PWD/build-handoff/final/pilot/libnodal_pilot.release.so
if [[ $2 == build ]]; then
  mkdir "$w/src"
  cp benchmarks/phase_field_surface_energy/fracture_rows/CMakeLists.txt "$here/probe.cc" "$w/src/"
  export OMPI_CXX=/usr/bin/g++
  cmake -S "$w/src" -B "$w/plugin" -DAspect_DIR="$PWD/build-handoff/build"
  cmake --build "$w/plugin" -j1
  exit
fi
for n in 8 16 32; do
  for ranks in 1 2; do
    target="$w/$2-$n-$ranks"
    mkdir "$target"
    if [[ $2 == replay ]]; then
      cp "$w/trials-$n.txt" "$target/trials.txt"
    fi
    cat > "$target/section.prm" <<EOF
include $PWD/benchmarks/growing_fault/nodal_friction/base.prm
set Additional shared libraries = $w/plugin/libfracture_rows.release.so, $pilot
set Output directory = output
set End time = 0
subsection Geometry model
  subsection Box
    set X repetitions = $((2*n))
    set Y repetitions = $n
  end
end
subsection Phase field
  set Fracture energy = 2
end
subsection Postprocess
  set List of postprocessors = first activation probe
end
EOF
    (cd "$target" && mpirun -np "$ranks" "$w/final/aspect-release" section.prm > run.log 2>&1)
  done
done
