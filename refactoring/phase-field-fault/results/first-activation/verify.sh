#!/bin/bash
# Run from the repository root with a fresh work directory containing final/aspect-release.
set -eu
g=$(realpath "$(dirname "$0")")
w=$(realpath "$1")
out="$w/tables"
test -x "$w/final/aspect-release"
mkdir "$out"
bash "$g/run.sh" "$w" build > "$w/plugin.log" 2>&1
bash "$g/run.sh" "$w" assemble
for test in intact frozen release; do
  python3 -B "$g/$test.py" "$w" "$out" > "$w/$test.log"
done
bash "$g/run.sh" "$w" replay
python3 -B "$g/replay.py" "$w" "$out"
sha256sum "$w/final/aspect-release" "$w/plugin/libfracture_rows.release.so"
python3 -B "$g/condensed.py" "$out"
reference="$g/../../stage7_reference.py"
if [[ -f "$reference" ]]; then
  python3 -B "$reference" > "$out/companion.txt"
  python3 -B "$g/compare.py" "$reference" "$out"
fi
python3 -B "$g/plot.py" "$out"
