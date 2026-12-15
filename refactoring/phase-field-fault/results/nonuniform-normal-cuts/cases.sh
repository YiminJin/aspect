#!/bin/bash
# Each failed Newton attempt retains its physical inputs, run log and any
# available moments. A crash or missing cost file stops the driver.
set -eu
g=$(realpath "$(dirname "$0")")
w=$(realpath "$1")
run_band() {
  python3 "$g/run.py" "$w" "$@" || test -f "$w/$1/cost"
}
case $2 in
  labels)
    for route in cut nodal; do
      for p in 4 1 2 8 16; do
        run_band "$route-p$p" "$route" 16 8 4 --mpa 110 --panels "$p"
      done
      for q in 6 8 12; do
        run_band "$route-q$q" "$route" 16 8 "$q" --mpa 110
      done
    done
    ;;
  controls)
    run_band fd cut 16 8 4 --mpa 110 --fd
    run_band mild-fd cut 16 8 4 --fd
    run_band history cut 16 8 4 --steps 2
    run_band restart cut 16 8 4 --steps 2 --resume history
    run_band clean cut 16 8 4 --mpa 110 --clean
    run_band retry cut 16 8 4 --mpa 110 --retry
    run_band slow cut 16 8 4 --clean
    run_band slow-retry cut 16 8 4 --retry
    run_band slow-nodal nodal 16 4 4
    run_band mild-nodal nodal 16 8 4
    run_band default-cut cut 32 8 4 --mpa 110 --tol 1e-9
    run_band default-nodal nodal 32 8 4 --mpa 110 --tol 1e-9
    ;;
  mesh)
    for n in 32 48 64; do
      run_band "cut-n$n" cut "$n" 8 4 --mpa 110
    done
    for n in 16 32 48 64; do
      run_band "mild-n$n" cut "$n" 8 4
    done
    ;;
  nodal)
    for n in 32 48 64; do
      run_band "nodal-n$n" nodal "$n" 8 4 --mpa 110
    done
    ;;
  cross)
    for p in 1 2 8 16; do
      run_band "refine-p$p" cut 32 8 4 --mpa 110 --panels "$p"
    done
    for q in 6 8 12; do
      run_band "refine-q$q" cut 32 8 "$q" --mpa 110
    done
    for e in 1 2 4 16; do
      run_band "segment-e$e" cut 16 "$e" 4 --mpa 110
      run_band "nodal-e$e" nodal 16 "$e" 4 --mpa 110
    done
    run_band combined cut 48 8 8 --mpa 110 --panels 8
    ;;
  ranks)
    run_band two cut 16 8 4 --mpa 110 --ranks 2 --fd
    run_band changed-ranks cut 16 8 4 --steps 2 --resume history --ranks 2
    ;;
  *) exit 2 ;;
esac
