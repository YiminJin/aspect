#!/usr/bin/env bash
# Cold-copy one complete ASPECT checkpoint into an empty destination.
set -eu
timer=$PWD/refactoring/phase-field-fault/results/aspect-first-growth/timed.py
cd "$x/case"
name=$1
parent=$2
end=$3
ranks=${4:-1}
test_case=${5:-direct}
solver=direct
keep=64
input=hold.prm
extra=
saved="$x/parents/${grid:-A}/$parent"
case "${grid:-A}" in
  A) ;;
  B) extra="subsection Finite seed
  set Schedule refinement = 2
end" ;;
  C) extra="subsection Geometry model
  subsection Box
    set X repetitions = 48
    set Y repetitions = 32
  end
end" ;;
  *) exit 2 ;;
esac
case "$test_case" in
  old|incompatible)
    keep=32
    saved="$y/direct2/restart/25"
    if test "$test_case" = old; then input=seed.prm; fi ;;
  wrong-wall) extra="subsection Boundary velocity model
  subsection Function
    set Function expression = 384.375*y;0
  end
end" ;;
  wrong-schedule) extra="subsection Finite seed
  set Schedule refinement = 2
end" ;;
  wrong-law) extra="subsection Finite seed
  set Final shear load = 81e6
end" ;;
  check|veto)
    extra="set Additional shared libraries = $x/probe/libseed_audit.release.so
subsection Time stepping
  set List of model names = finite seed loading, $test_case growth
end" ;;
  limited) extra='set Max nonlinear iterations = 3' ;;
  krylov) solver='distributed Krylov' ;;
  direct) ;;
  *) exit 2 ;;
esac
slot=$((1+parent%keep))
grep -qx "timestep_number $((parent+1))" "$saved/metadata.txt"
mkdir "$w/$name"
mkdir "$w/$name/restart"
cp -r "$saved" "$w/$name/restart/$(printf '%02d' "$slot")"
# Optional accepted output prefix for a continued calculation. Only
# the native checkpoint above supplies initial data to ASPECT.
if test -n "${prefix:-}"; then
  for record in "$w/$prefix"/{step,high,rejected}*.bin; do
    if [[ "$record" =~ ([0-9]{4}).bin$ ]] && ((10#${BASH_REMATCH[1]} <= parent)); then
      ln "$record" "$w/$name/"
    fi
  done
  cp "$w/$prefix"/geometry*.txt "$w/$name/"
  for file in work sections; do
    awk -v n="$parent" '$1<=n' "$w/$prefix/$file.txt" > "$w/$name/$file.txt"
  done
fi
cat > "$name.prm" <<EOF
include $input
set Resume computation = true
set Output directory = $w/$name
set End time = $end
subsection Checkpointing
  set Number of checkpoints to keep = $keep
  set Steps between checkpoint = 1
  set Resume checkpoint = $slot
end
subsection Solver parameters
  set Growing fault linear solver = $solver
end
$extra
EOF
"$a/aspect" --validate "$name.prm" > "$x/logs/$name.validate" 2>&1
python3 "$timer" mpirun --bind-to none -np "$ranks" "$a/aspect" "$name.prm" > "$x/logs/$name" 2>&1
