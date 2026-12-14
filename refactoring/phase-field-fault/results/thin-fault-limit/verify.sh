#!/bin/bash
# From the checkout root. Supply a fresh directory with the matched executable.
set -eu
g=$(realpath "$(dirname "$0")")
w=$(realpath "$1")
out=$w/tables
test -x "$w/aspect-release"
mkdir "$out"
TIMEFORMAT='%3R %3U %3S'
timed() {
  echo "$1" >&2
  shift
  time "$@"
}
(cd "$w" && timed unit ./aspect-release --test > unit.log)
(cd "$w" && timed focused mpirun -np 2 ./aspect-release --test '*cohesive*,*signed*' > focused.log)
timed build bash "$g/run.sh" "$w" build > "$w/build.log"
timed kernel python3 -B "$g/kernel.py" "$out"
timed harmonic python3 -B "$g/resolution.py" "$w" "$out" > "$w/resolution.log"
timed transfer bash "$g/run.sh" "$w" harmonic
timed projection python3 -B "$g/line_check.py" "$w" "$out"
timed onset python3 -B "$g/onset.py" "$w" "$out"
timed frozen_rows bash "$g/run.sh" "$w" slab
timed check_onset python3 -B "$g/slab_check.py" "$w" "$out" slab
timed coupled python3 -B "$g/advance.py" "$w" "$out" > "$w/coupled.log"
timed accepted_rows bash "$g/run.sh" "$w" accepted
timed check_endpoints python3 -B "$g/slab_check.py" "$w" "$out" accepted
timed clock python3 -B "$g/clock_check.py" "$out"
timed moving python3 -B "$g/moving.py" "$out"
if [[ -f "$g/../../stage8_reference.py" ]]; then
  timed reference python3 -B "$g/../../stage8_reference.py" > "$out/companion.txt"
  timed compare python3 -B "$g/reference_check.py" "$out"
fi
timed plot python3 -B "$g/plot.py" "$out"
sha256sum "$w/aspect-release" "$w/operator/libfracture_rows.release.so"
