#!/bin/bash
# Run from the repository root. Every case needs a fresh output directory.
set -eu
g=$(realpath "$(dirname "$0")")
y=$(realpath "$1")
band() {
  python3 "$g/run.py" "$y" "$1" cut 16 8 4 "${@:2}"
}
case $2 in
  uniform)
    band uniform-old --steps 16 --old
    band uniform-new --steps 16
    ;;
  joint25|joint10)
    cap=.${2#joint}
    band "$2-old" --steps 512 --cap "$cap" --save 136 --old
    band "$2-new" --steps 512 --cap "$cap" --save 136
    ;;
  acceleration)
    band resume --steps 512 --cap .25 --resume joint25-new --end .1385 --save 136
    ;;
  serial)
    band projected --steps 512 --cap .25 --resume joint25-new --end .134 --projected
    band boundary --panels 1 --steps 2 --end .25 --fd
    band clean --steps 4 --end .25
    band retry --steps 2 --end .25 --retry
    for test in weight force redistribute bad-check; do
      if band "$test" --steps 4 --end .125 --inject "$test"; then exit 1; fi
    done
    band history --steps 2 --save 1
    band restart --steps 2 --save 1 --resume history --id 2
    ;;
  action)
    band action --steps 2 --end .25 --fd
    ;;
  parallel)
    band split --panels 1 --steps 2 --end .25 --fd --ranks 3
    band repartition --steps 2 --save 1 --resume history --id 2 --ranks 2
    band repartition-fast --steps 512 --cap .25 --resume joint25-new --end .134 --ranks 2
    if band split-negative --steps 4 --end .125 --inject redistribute --ranks 3; then exit 1; fi
    ;;
  match)
    python3 "$g/run.py" "$y" match-old cut 32 8 8 --panels 3 --steps 4 --old
    python3 "$g/run.py" "$y" match-new cut 32 8 8 --panels 3 --steps 4
    ;;
  *) exit 2 ;;
esac
