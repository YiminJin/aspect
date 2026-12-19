#!/usr/bin/env bash
# One process per cold restart. The grid contains absolute proposals only.
set -euo pipefail
parent=$1
partition=$2
solver=$3
run=${parent:0:1}
j=${parent:1}
slot=$((j%64+1))
label=$parent-$partition-$solver
out=$z/$label
cpdir=$u/parents/$run/$j
mkdir "$out"
mkdir "$out/restart"
grep -qx "timestep_number $((j+1))" "$cpdir/metadata.txt"
cp -r "$cpdir" "$out/restart/$(printf '%02d' "$slot")"
case $partition in
  w399-*) grid=$u/$partition/partition.txt ;;
  *) grid=$z/windows/$parent-$partition/partition.txt ;;
esac
cp "$grid" "$out/partition.txt"
stop=$(tail -n1 "$grid")
case $solver in
  release) exe=$a/aspect ;;
  interior) exe=$t/interior/aspect ;;
  *) exit 2 ;;
esac
refinement=1
if test "$run" = D; then refinement=4; fi
timer="$PWD/$r/aspect-first-growth/timed.py"
cd "$z/case"
cat > "$label.prm" <<EOF
include hold.prm
set Resume computation = true
set Output directory = $out
set End time = $stop
subsection Finite seed
  set Schedule refinement = $refinement
end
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
"$exe" --validate "$label.prm" > "$z/logs/$label.validate" 2>&1
python3 "$timer" mpirun --bind-to none -np 1 "$exe" "$label.prm" > "$z/logs/$label" 2>&1
grep -q "Termination requested by criterion: end time" "$z/logs/$label"
tail -n1 "$z/logs/$label"
