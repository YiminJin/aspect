#!/usr/bin/env bash
# Read only completed runs. Supply a new report directory.
set -eu
here=$(realpath "$(dirname "$0")")
root=$(realpath "$1")
out=$(realpath -m "$2")
mkdir "$out"
export PYTHONPATH=$PWD/benchmarks/growing_fault/nodal_friction:$here:$here/..
for test in evidence transport sharp; do
  python3 -B "$here/$test.py" "$root" "$out"
done
python3 -B "$here/refine.py" "$out"
python3 -B "$here/../figure.py" "$out" "$out/moving.png"
