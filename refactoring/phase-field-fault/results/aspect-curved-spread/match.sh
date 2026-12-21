#!/usr/bin/env bash
# Serial replay, physical audit and reduction from the last native accepted pair.
set -euo pipefail
label=$1
for ((i=$2; i<=$3; ++i)); do
  printf -v suffix '%02d' "$i"
  test -f "$t/$label/$suffix/complete"
  python3 -u "$s/native.py" "$label" "$i" "$i"
  python3 -u "$s/native_audit.py" "$label" "$i" "$i"
  python3 -u "$s/reach20.py" "@$label" "$i" "$i"
  python3 -u "$s/compact.py" "$label$suffix"
done
