#!/bin/bash
# Reuse the measured raw tensor controls. Recheck every candidate profile
# and compression output against those controls before using the observer.
set -euo pipefail
p=$(realpath "$(dirname "$0")/../overnight-4b-to-6/5")
w=$(realpath "$1")
dest=$w/regression
mkdir "$dest" "$dest/tables"
ln -s "$w/combined" "$dest/final"
for case in free-tensor mixed-tensor uniform-tensor bp-ref; do
  ln -s "$w/baseline/$case" "$dest/"
done
run() {
  python3 "$p/crop.py" "$w/combined/aspect-release" "$dest/$1" "${@:2}"
}
run serial --ranks 1
run free
run split --end 2
run split --resume
run mixed --creep 10
run uniform --creep 0
run coarse --ceiling 1600
run half --ceiling 800
for case in serial free split mixed uniform coarse half; do
  for file in "$dest/$case/output"/{fault-profile-*.txt,bp3-compression.txt}; do
    cmp "$file" "$w/baseline/$case/output/$(basename "$file")"
  done
done
python3 "$p/check.py" "$dest" "$dest/tables"
cd "$w/combined"
./aspect-release --test > unit.log 2>&1
mpirun -np 2 ./aspect-release --test '*cohesive*,*signed*' > focused.log 2>&1
