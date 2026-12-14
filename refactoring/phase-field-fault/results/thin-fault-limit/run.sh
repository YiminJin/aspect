#!/bin/bash
# Use the existing private plugin CMake recipe. Neither pilot nor SDK is rebuilt.
set -eu
here=$(realpath "$(dirname "$0")")
w=$(realpath "$1")
pilot=$PWD/build-handoff/final/pilot/libnodal_pilot.release.so
if [[ $2 == build ]]; then
  mkdir "$w/probe"
  cp benchmarks/phase_field_surface_energy/fracture_rows/CMakeLists.txt "$here/probe.cc" "$w/probe/"
  export OMPI_CXX=/usr/bin/g++
  cmake -S "$w/probe" -B "$w/operator" -DAspect_DIR="$PWD/build-handoff/build"
  cmake --build "$w/operator" -j1
  exit
fi
run_probe() {
  local name=$1 n=$2 ell=$3 input=$4
  for ranks in 1 2; do
    target="$w/$name-$ranks"
    mkdir "$target"
    cp "$w/$name.txt" "$target/$input.txt"
    cat > "$target/section.prm" <<EOF
include $PWD/benchmarks/growing_fault/nodal_friction/base.prm
set Additional shared libraries = $w/operator/libfracture_rows.release.so, $pilot
set Output directory = output
set End time = 0
subsection Geometry model
  subsection Box
    set X repetitions = $((2*n))
    set Y repetitions = $n
  end
end
subsection Phase field
  set Fracture energy = 16
  set Length scale = $ell
end
subsection Postprocess
  set List of postprocessors = thin fault probe
end
EOF
    (cd "$target" && mpirun -np "$ranks" "$w/aspect-release" section.prm > run.log 2>&1)
  done
}
if [[ $2 == harmonic ]]; then
  run_probe harmonics 8 .25 harmonics
elif [[ $2 == accepted ]]; then
  for n in 32 64; do
    run_probe "accepted-0.25-$n" "$n" .25 slab
  done
else
  for ell in 0.25 0.125; do
    for n in 32 64; do
      run_probe "slab-$ell-$n" "$n" "$ell" slab
    done
  done
fi
