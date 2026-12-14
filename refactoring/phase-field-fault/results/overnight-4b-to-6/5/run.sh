#!/bin/bash
set -eu
w=$(realpath "$1")
here=$(dirname "$0")
crop() {
  python3 -B "$here/crop.py" "$w/final/aspect-release" "$w/$1" "${@:2}"
}
if [[ $2 == serial ]]; then
  crop serial --ranks 1
  exit
fi
if [[ $2 == pairs ]]; then
  crop free
  crop split --end 2
  crop split --resume
  crop mixed --creep 10
  crop uniform --creep 0
  crop coarse --ceiling 1600
  crop half --ceiling 800
fi
for name in free mixed uniform; do
  args=()
  if [[ $name == mixed ]]; then args=(--creep 10); fi
  if [[ $name == uniform ]]; then args=(--creep 0); fi
  python3 -B "$here/crop.py" "$w/tensor/aspect-release" "$w/$name-tensor" "${args[@]}"
  for f in "$w/$name/output"/{fault-profile-*.txt,bp3-compression.txt}; do
    cmp "$f" "$w/$name-tensor/output/$(basename "$f")"
  done
done
