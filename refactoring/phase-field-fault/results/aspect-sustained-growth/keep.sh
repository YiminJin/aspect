#!/usr/bin/env bash
# Copy a completed slot before it can be reused. The driver writes the
# metadata with the time and step number of the next proposal.
set -eu
id=$1
shift
for j in "$@"; do
  src="$w/$id"
  slot=$(printf '%02d' "$((1+j%64))")
  until test -s "$src/step$(printf '%04d' "$((j+1))").bin"; do sleep 8; done
  path="$src/restart/$slot"
  grep -qx "timestep_number $((j+1))" "$path/metadata.txt"
  mkdir -p "$x/parents/$id"
  cp -r "$path" "$x/parents/$id/$j"
  echo "$id $j $slot $(head -1 "$path/metadata.txt")"
done
