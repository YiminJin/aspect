#!/usr/bin/env bash
# Each job owns one process and one thread. A failed refinement is retained
# for diagnosis and does not prevent the independent jobs from finishing.
set -euo pipefail
family=$1
shift
result=0
for level in "$@"; do
  for event in 351 399; do
    options=()
    if test "$event" = 351 && { test "$level" = 1 || test "$level" = 2 || test "$level" -ge 16; }; then
      options=(--follow)
    fi
    label=w$event-$family-$level
    test ! -e "$u/windows/$label"
    echo "Starting $label $(date)"
    if ! python3 "$b/windows.py" "$u" "$event" "$family" "$level" "${options[@]}" \
         > "$u/logs/reference-$label" 2>&1; then
      echo "Failed $label"
      result=1
    fi
  done
done
exit "$result"
