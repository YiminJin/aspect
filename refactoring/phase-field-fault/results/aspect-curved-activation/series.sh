#!/usr/bin/env bash
set -euo pipefail
for label in "$@"; do
  python3 "$c/solve.py" "$label" > "$t/logs/fe-$label" 2>&1
  echo "$label" "$(tail -1 "$t/logs/fe-$label")"
done
