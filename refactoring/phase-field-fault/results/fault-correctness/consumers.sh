#!/bin/bash
# Observation only. The inputs intentionally select uncorrected ASPECT consumers.
set -eu
sdk=$1
loading=$2
out=$3
mkdir "$out"
bulk=$PWD/benchmarks/fixed_fault/bulk_stokes_patch
cat > "$out/stress.prm" <<PRM
include $bulk/common.prm
include $bulk/mature.prm
set End time = 0
set Pressure normalization = no
subsection Boundary velocity model
 set Prescribed velocity boundary indicators = left:function, right:function, bottom:function, top x:function
end
subsection Boundary traction model
 set Prescribed traction boundary indicators = top y:function
 subsection Function
  set Function expression = 0;-2
 end
end
set Additional shared libraries = $sdk/bulk/libbulk_stokes_patch.release.so
set Output directory = $out/stress
subsection Geometry model
 subsection Box
  set X repetitions = 4
  set Y repetitions = 4
 end
end
subsection Initial composition model
 subsection Function
  set Function expression = 0;0;8;.2
 end
end
subsection Material model
 subsection Phase field fault
  set Resistance law = patch kinematics
  set Slip speed prescription = patch kinematics
  set Patch speed = 1e-20
  set Background shear traction = 1
 end
end
subsection Postprocess
 set List of postprocessors = visualization, velocity statistics
 subsection Visualization
  set List of output variables = stress, shear stress, stress second invariant, named additional outputs
 end
end
PRM
# Observations match the positive-distance plateau of the analytical lift.
cat > "$out/observations.txt" <<DATA
# POINTS: 2 2
-62.5 0 -2.5e-10 4.330127018922193e-10
187.5 0 -2.5e-10 4.330127018922193e-10
-62.5 125 -2.5e-10 4.330127018922193e-10
187.5 125 -2.5e-10 4.330127018922193e-10
DATA
cat > "$out/lift.prm" <<PRM
include $PWD/benchmarks/fixed_fault/midpoint_age/balanced.prm
set End time = 10000000
subsection Adiabatic conditions model
 subsection Function
  set Function expression = 293;0;2700
 end
end
subsection Material model
 subsection Phase field fault
  set Friction normal stress = resolved normal traction
  set Background compression = 50000000
 end
end
subsection Boundary traction model
 subsection Function
  set Function expression = 0;0
 end
end
set Output directory = $out/lift
set Additional shared libraries = $loading
subsection Time stepping
 subsection Function
  set Function expression = 10000000
 end
end
subsection Temperature field
 set Temperature method = field
end
subsection Initial temperature model
 subsection Function
  set Function expression = 300+x
 end
end
subsection Material model
 subsection Simple model
  set Thermal conductivity = 0
 end
end
subsection Postprocess
 set List of postprocessors = visualization, boundary velocity residual statistics, velocity statistics
 subsection Visualization
  set List of output variables = boundary velocity residual, strain rate
  set Time between graphical output = 0
 end
 subsection Boundary velocity residual statistics
  set Use ascii data = true
  set Data file name = observations.txt
  set Data directory = $out/
 end
end
PRM
for case in stress lift; do
  "$sdk/aspect-release" "$out/$case.prm" > "$out/$case.log" 2>&1
done
cat > "$out/dg.prm" <<PRM
include $out/lift.prm
set Output directory = $out/dg
subsection Discretization
 set Use discontinuous temperature discretization = true
end
PRM
"$sdk/aspect-release" "$out/dg.prm" > "$out/dg.log" 2>&1
# Uniform initial field removes the volume term. Only right-wall DG inflow
# has a nonzero temperature jump on the first step.
cat > "$out/inflow.prm" <<PRM
include $out/dg.prm
set Output directory = $out/inflow
subsection Initial temperature model
 subsection Function
  set Function expression = 300
 end
end
subsection Boundary temperature model
 set Fixed temperature boundary indicators = right
 set List of model names = function
 subsection Function
  set Function expression = 310
 end
end
PRM
"$sdk/aspect-release" "$out/inflow.prm" > "$out/inflow.log" 2>&1
