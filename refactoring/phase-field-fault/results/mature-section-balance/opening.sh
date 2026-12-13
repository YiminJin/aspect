#!/bin/bash
# Localized tensile initial stress at the bottom of the small balanced profile.
set -eu
out=$1
for ranks in 1 2; do
  for mode in prescribed free filtered; do
    run=$out/region/$mode-$ranks
    mkdir "$run"
    start=35
    amplitude=1.2e8
    if [[ $mode == free ]]; then start=120; fi
    if [[ $mode == filtered ]]; then amplitude=2.e10; fi
    stress="if((x>65)&(x<80)&(y<5),$amplitude,1e5)"
    cat > "$run/in.prm" <<PRM
include $out/region/veto-$ranks/case.prm
set Output directory = $run/output
set End time = 0
subsection Material model
  subsection Phase field fault
    set Slip speed prescription = BP3 deep creep
    set Deep creep start arclength = $start
    set Normal traction filter length = 20
  end
end
subsection Initial composition model
  subsection Function
    set Function expression = $stress;$stress;0;.35
  end
end
PRM
    status=0
    mpirun -np "$ranks" "$out/aspect-release" "$run/in.prm" > "$run/log" 2>&1 || status=$?
    grep -a 'Fault contact closure' "$run/log"
    if [[ $mode == prescribed ]]; then
      test "$status" = 0
      grep -aEq 'closure accepted .*inside=1 raw_violations=[1-9].*raw_Pa=-.*filtered_Pa=[1-9]' "$run/log"
    else
      test "$status" != 0
      result=raw
      if [[ $mode == filtered ]]; then result=filtered; fi
      grep -aq "closure rejected-$result .*inside=1 raw_violations=[1-9]" "$run/log"
      test "$(grep -c "^rejected-$result " "$run/output/bp3-compression.txt")" = 9
      test ! -e "$run/output/age-patch.csv"
    fi
  done
done
