#!/usr/bin/env bash
# Each invocation is a single serial slot. Claims prevent duplicate restarts.
set -eu
mkdir -p "$z/claims"
failed=0
for name in A349-loose D1558-1 D1558-loose A349-fine A349-shift D1370-fine D1370-shift \
            D1370-loose D1370-decision D1370-2 D1558-fine D1558-shift A349-decision D1558-decision \
            D1370-1 D1558-2 A349-1 D1306-loose D1306-decision D1306-1 D1306-2 D1306-fine D1306-shift; do
  if ! mkdir "$z/claims/$name" 2>/dev/null; then continue; fi
  case $name in
    *-decision|*-loose) module=control ;;
    *) module=cases ;;
  esac
  echo "$name $(date)"
  if ! python3 "$b/$module.py" "${name%-*}" "${name#*-}" > "$z/logs/$name" 2>&1; then
    tail -n12 "$z/logs/$name"
    failed=1
  fi
done
exit "$failed"
