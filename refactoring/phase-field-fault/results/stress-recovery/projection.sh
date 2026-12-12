#!/usr/bin/env bash
# Run from the source root with a matched build and a new destination.
set -eu
sdk=$(realpath "$1")
out=$(realpath -m "$2")
mkdir "$out"
export ASPECT_SOURCE_DIR=$PWD OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 DEAL_II_NUM_THREADS=1 MKL_NUM_THREADS=1
bulk=$PWD/benchmarks/fixed_fault/bulk_stokes_patch
for route in boundary interior; do
  d=$out/$route
  mkdir "$d"
  geometry='boundary spanning'
  scheme='iterated Newton Stokes'
  settings='set Fault vertices = 0,.5; .3333333333333333,.5; 1,.5
    set Slip speed prescription = piecewise linear patch'
  if [[ $route == interior ]]; then
    geometry='fixed interior'
    scheme='iterated Stokes'
    settings='set Fault vertices = .22,.5; .45,.5; .78,.5
    set Profile half width = .55
    set Background shear traction = 1'
  fi
  cat > "$d/case.prm" <<EOF
include $bulk/common.prm
include $bulk/mature.prm
set End time = .025
set Maximum time step = .025
set Maximum first time step = .025
set Nonlinear solver scheme = single Advection, $scheme
set Additional shared libraries = $sdk/bulk/libbulk_stokes_patch.release.so
set Output directory = $d
subsection Geometry model
  subsection Box
    set X repetitions = 4
    set Y repetitions = 4
  end
end
subsection Material model
  set Model name = mature projection patch
  subsection Phase field fault
    set Fault geometry = $geometry
    set Background compression =
    $settings
  end
end
subsection Initial composition model
  subsection Function
    set Function expression = 0;0;0;.2
  end
end
subsection Boundary composition model
  subsection Function
    set Function expression = 0;0;0;.2
  end
end
subsection Boundary velocity model
  subsection Function
    set Function expression = .1+.2*y*y;0
  end
end
subsection Postprocess
  set List of postprocessors = velocity statistics
end
EOF
  mpiexec -np 2 "$sdk/aspect-release" "$d/case.prm" > "$d/log" 2>&1
done
pilot=benchmarks/growing_fault/nodal_friction
for case in q2 q6 rigid moving; do
  order=6 speed=0 mode=signed-rsf
  case $case in
    q2) order=2 ;;
    rigid) mode=rigid ;;
    moving) speed=.125 ;;
  esac
  python3 -B "$pilot/run.py" "$sdk/aspect-release" "$sdk/samples/libnodal_pilot.release.so" "$out/$case" \
    --mode "$mode" --speed "$speed" --cells 16 --order "$order" --projection-samples --ranks 2
done
python3 -B "$(dirname "$0")/projection.py" "$out"
