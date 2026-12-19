#!/usr/bin/env bash
# Offline only. Pass the run root and the retained 19D flat directory.
set -eu
e=$PWD/refactoring/phase-field-fault/results/aspect-first-growth
x=$1
flat=$2
mkdir -p "$x/checks"
check () {
    local name=$1 first=$2 last=$3 base=${4:-direct2}
    test -s "$x/$name/step$(printf '%04d' "$last").bin"
    python3 -u "$e/check20a.py" "$x/$name" "$flat" "$x/checks/$name" \
        --first "$first" --last "$last" --base "$x/$base" > "$x/logs/check-$name"
    tail -1 "$x/logs/check-$name"
}
case "$3" in
  ramp) check direct2 0 108 ;;
  direct)
    check pending2 89 89
    check formed1 90 91 pending2
    check fd1 77 77
    check veto 88 89
    ;;
  krylov)
    check earlympi 41 42
    check krylov 88 91
    check secondK 105 108
    python3 "$e/controls.py" "$x" "$flat" > "$x/logs/controls"
    cat "$x/logs/controls"
    ;;
esac
