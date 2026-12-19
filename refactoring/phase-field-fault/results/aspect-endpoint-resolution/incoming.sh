#!/usr/bin/env bash
# Test the incoming interval on its own, with nominal targets after 43.75 us.
set -euo pipefail
result=0
for family in incoming uniform; do
  sizes="1 2 4 8 16 32 64 128"
  if test "$family" = uniform; then
    # 2, 4, 8 and 16 have identical prefixes in the upstream runs.
    sizes="32 64 128"
  fi
  for level in $sizes; do
    name=w399-$family-$level
    test ! -e "$u/windows/$name"
    echo "Starting $name $(date)"
    if ! python3 "$b/windows.py" "$u" 399 "$family" "$level" > "$u/logs/reference-$name" 2>&1; then
      echo "Failed $name"
      result=1
    fi
  done
done
exit "$result"
