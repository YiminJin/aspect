#!/bin/bash
# Reuse the small balanced case and contact region. Omit only the historical
# mesh inventory callback that assumes the full production footprint.
set -eu
export OMPI_CXX=/usr/bin/g++
src=$4/src
mkdir -p "$src"
cp "$2"/compression-src/{CMakeLists.txt,*.cc,*.h} "$src/"
sed -i 's/{ write_footprint(); }/{ }/' "$src/historical_profile.cc"
cmake -S "$src" -B "$4/plugin" -DAspect_DIR="$1"
cmake --build "$4/plugin" -j2
for n in 1 2; do
  for mode in veto open; do
    d=$4/$mode-$n
    mkdir "$d"
    cat > "$d/case.prm" <<PRM
include $3/veto-$n/case.prm
set Output directory = $d/output
set Additional shared libraries = $4/plugin/libbp3_qd.release.so
subsection Mesh refinement
 set Strategy = BP3 historical footprint
 subsection BP3 historical footprint
  set Refine bottom contact = true
 end
end
subsection Material model
 subsection Phase field fault
  set Allow filtered prescribed contact closure = true
 end
end
PRM
    if [[ $mode == veto ]]; then
      VETO_RECOVERY=1 mpirun -np "$n" "$2/aspect-release" "$d/case.prm" > "$d/log" 2>&1
      test "$(grep -c 'Fault contact closure accepted' "$d/log")" = 6
      cmp "$d/output/bp3-compression.txt" "$3/veto-$n/output/bp3-compression.txt"
    else
      cat >> "$d/case.prm" <<PRM
subsection Initial composition model
 subsection Function
  set Function expression = 1.1e8;1.1e8;0;.35
 end
end
PRM
      if mpirun -np "$n" "$2/aspect-release" "$d/case.prm" > "$d/log" 2>&1; then exit 1; fi
      grep -aq 'Fault contact closure rejected-raw' "$d/log"
      test "$(grep -c '^rejected-raw 0 0 0 0 0 ' "$d/output/bp3-compression.txt")" = 9
      test "$(grep -c '^accepted ' "$d/output/bp3-compression.txt")" = 0
    fi
  done
done
