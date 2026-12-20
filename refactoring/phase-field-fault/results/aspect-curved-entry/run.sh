#!/usr/bin/env bash
# One private process group, from the integration root.
set -euo pipefail
label=$1
slope=$2
strike=$3
normal=$4
stop=$5
ranks=${6:-1}
case_dir=$z/$label
timer=$PWD/refactoring/phase-field-fault/results/aspect-first-growth/timed.py
mkdir "$case_dir"
cd "$case_dir"
cp "$z/seed"/{seed.prm,libfinite_seed.release.so} .
printf '%s %s %s\n' "$slope" "$strike" "$normal" > entry.rule
mkdir stage
cat > entry.prm <<EOF
include seed.prm
set Output directory = stage
set End time = $stop
subsection Checkpointing
  set Steps between checkpoint = ${save:-0}
  set Number of checkpoints to keep = ${keep:-4}
end
EOF
if test -n "${checkpoint:-}"; then
  mkdir stage/restart
  cp -r "$checkpoint" stage/restart/01
  cat >> entry.prm <<EOF
set Resume computation = true
subsection Checkpointing
  set Resume checkpoint = 1
end
EOF
fi
if test -n "${grid:-}"; then
  cp "$grid" stage/partition.txt
  cat >> entry.prm <<EOF
set Additional shared libraries = ./libfinite_seed.release.so, $z/cap/libwindow_partition.release.so
subsection Time stepping
  set List of model names = finite seed loading, window partition
end
EOF
fi
if test -n "${manufactured:-}"; then touch fixed; fi
if test -n "${backend:-}"; then
  cat >> entry.prm <<EOF
subsection Solver parameters
  set Growing fault linear solver = $backend
end
EOF
fi
exe=$z/entry/aspect
"$exe" --validate entry.prm > validate.log 2>&1
python3 "$timer" mpirun --bind-to none -np "$ranks" "$exe" entry.prm > run.log 2>&1
grep -q "Termination requested by criterion: end time" run.log
tail -n1 run.log
