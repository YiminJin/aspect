#!/bin/bash
# A memoryless benchmark law under zero applied shear. The first trial
# has positive speed but both terms defining its stopping scale vanish.
set -eu
out=$1
for method in picard newton; do
  run=$out/unloaded-$method
  mkdir "$run"
  solver=Stokes
  if [[ $method == newton ]]; then solver='Newton Stokes'; fi
  cat > "$run/input.prm" <<PRM
include $PWD/benchmarks/fixed_fault/fixed_fault.prm
set Additional shared libraries = $out/hanging/libmature_midpoint_patch.release.so
set Output directory = $run/output
set Nonlinear solver scheme = single Advection, iterated $solver
set End time = 0
subsection Material model
  subsection Phase field fault
    set Background shear traction = 0
    set Resistance law = linear dashpot
    set Dashpot impedance = 0
  end
end
subsection Boundary traction model
  subsection Function
    set Function expression = 0;0
  end
end
subsection Postprocess
  set List of postprocessors = velocity statistics
end
PRM
  if "$out/aspect-release" "$run/input.prm" > "$run/log" 2>&1; then exit 1; fi
  tr -s "[:space:]" " " < "$run/log" | grep -aoE "no resolved bulk support|zero force scale"
done
