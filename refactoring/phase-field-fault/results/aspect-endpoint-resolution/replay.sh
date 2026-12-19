#!/usr/bin/env bash
# Start one ASPECT window from the untouched native pre- or post-grant state.
# Arguments are the A event identifier, partition family and subdivision count.
set -euo pipefail
timer="$PWD/refactoring/phase-field-fault/results/aspect-first-growth/timed.py"
source_root=$u
history=$u
if test "$1" = 399 && test "$2" != upstream && test "$2" != incoming && test "$2" != uniform; then
  source_root=$x
  history=$w
fi
read -r parent stop name < <(python3 "$b/windows.py" "$u" "$@" --native "$history")
saved=$source_root/parents/A/$parent
slot=$((1+parent%64))
grep -qx "timestep_number $((parent+1))" "$saved/metadata.txt"
mkdir "$u/$name/restart"
cp -r "$saved" "$u/$name/restart/$(printf '%02d' "$slot")"
cd "$u/case"
cat > "$name.prm" <<EOF
include hold.prm
set Resume computation = true
set Output directory = $u/$name
set End time = $stop
subsection Checkpointing
  set Number of checkpoints to keep = 64
  set Steps between checkpoint = 0
  set Resume checkpoint = $slot
end
set Additional shared libraries = ./libfinite_seed.release.so, $u/cap/libwindow_partition.release.so
subsection Time stepping
  set List of model names = finite seed loading, window partition
end
EOF
"$a/aspect" --validate "$name.prm" > "$u/logs/$name.validate" 2>&1
python3 "$timer" mpirun --bind-to none -np 1 "$a/aspect" "$name.prm" > "$u/logs/$name" 2>&1
