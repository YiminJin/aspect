#!/usr/bin/env bash
# One ASPECT job at a time in this queue. Fresh destinations only.
set -euo pipefail
export z=$t/native keep=12
unset backend save manufactured
for label in "$@"; do
  grid=$t/partitions/${label#mpi}
  case "$label" in
    u*|v*|mpiu*|mpiv*) slot=05 ;;
    *) slot=07 ;;
  esac
  ranks=1
  if [[ $label == mpi* ]]; then ranks=2; fi
  export grid checkpoint=$old/rising/stage/restart/$slot
  printf '%s %s\n' "$label" "$(date -u)"
  bash "$b/run.sh" "$label" .08 6 6 "$(tail -1 "$grid")" "$ranks"
done
