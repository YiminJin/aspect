#!/usr/bin/env bash
# Source env.sh first. Keep the 20C.8 and 20C.9 binaries for separate controls.
set -eu
export z="$t/eight";mkdir -p "$z/seed";sed -n '/^cmake -S \. -B/,/^cmake --build "\$a" --target aspect/p; /^cmake -S benchmarks/,/^cmake --build "\$z\/seed"/p' "$b/baseline.sh" |sed 's/-j3/-j1/' > "$z/base.sh"
a="$z/build" bash -e "$z/base.sh"
python3 "$b/build.py" patch geometry compile link
python3 "$w/build_replay.py"
python3 "$s/build_spread.py"
cp "$z"/seed/{libfinite_seed.release.so,seed.prm} "$t/seed/"
python3 "$v/build_hold.py"
