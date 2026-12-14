#!/bin/bash
set -eu
w=$(realpath "$1")
for n in ${3:-4 8 16 32}; do
  case_dir="$w/seed-$n"
  if [[ $2 == assemble ]]; then
    mkdir "$case_dir"
    cat > "$case_dir/assemble.prm" <<EOF
include $PWD/benchmarks/growing_fault/nodal_friction/base.prm
set Additional shared libraries = $w/seed-build/libfracture_rows.release.so, $PWD/build-handoff/final/pilot/libnodal_pilot.release.so
set Output directory = assemble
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
  set List of postprocessors = fracture row probe
end
EOF
  else
    test -s "$case_dir/states.txt"
    sed 's/directory = assemble/directory = replay/' "$case_dir/assemble.prm" > "$case_dir/replay.prm"
  fi
  (cd "$case_dir" && "$w/final/aspect-release" "$2.prm" > "$2.log" 2>&1)
done
