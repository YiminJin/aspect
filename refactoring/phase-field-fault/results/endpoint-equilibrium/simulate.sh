#!/bin/bash
# Use the private fixture and scratch executable, one MPI rank at a time.
set -eu
here=$(realpath "$(dirname "$0")")
base=$(realpath "$1")
s=$(realpath "$2")
for profile in original compatible signed; do
  folder=$s/$profile
  cases=(twin resumed stationary projection)
  if [[ $profile == signed ]]; then
    mkdir "$folder"
    python3 "$here/../midpoint-history/simulator.py" "$base" "$folder" signed
    cases=(twin resumed)
  fi
  ln -s "$s/operator" "$folder/operator"
  for mode in "${cases[@]}"; do
    echo "$profile $mode"
    time bash "$s/simulator.sh" "$folder" "$mode"
  done
  cmp "$folder/"{twin,resumed}/step-2-0.txt
done
