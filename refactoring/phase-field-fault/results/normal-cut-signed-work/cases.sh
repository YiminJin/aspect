#!/bin/bash
set -eu
g=$(realpath "$(dirname "$0")")
w=$(realpath "$1")
run_case() {
  python3 "$g/run.py" "$w" "$@" || test -f "$w/$1/cost"
}
case $2 in
  first)
    run_case slow cut 16 8 4 --clean
    run_case slow-retry cut 16 8 4 --retry
    run_case clean cut 16 8 4 --mpa 110 --clean
    run_case retry cut 16 8 4 --mpa 110 --retry
    run_case history cut 16 8 4 --steps 2
    run_case restart cut 16 8 4 --steps 2 --resume history
    ;;
  probes)
    for i in 1 2 3; do run_case "negative-$i" cut 16 8 4 --clean --corrupt "$i"; done
    run_case fd cut 16 8 4 --mpa 110 --fd
    run_case mild-fd cut 16 8 4 --fd
    run_case slow-nodal nodal 16 4 4
    run_case mild-nodal nodal 16 8 4
    run_case nodal-p4 nodal 16 8 4 --mpa 110
    run_case default-cut cut 32 8 4 --mpa 110 --tol 1e-9
    run_case default-nodal nodal 32 8 4 --mpa 110 --tol 1e-9
    ;;
  weak)
    for n in 16 32 48 64; do run_case "mild-n$n" cut "$n" 8 4; done
    ;;
  strong)
    run_case cut-p4 cut 16 8 4 --mpa 110
    for n in 32 48 64; do run_case "cut-n$n" cut "$n" 8 4 --mpa 110; done
    run_case cut-q8 cut 16 8 8 --mpa 110
    run_case refine-q8 cut 32 8 8 --mpa 110
    ;;
  time)
    for load in 55 110; do
      for steps in 2 4 8 16; do
        if [[ $load == 55 && $steps == 2 ]]; then continue; fi
        dt=$(python3 -c "print(.5/$steps)")
        run_case "t$load-$steps" cut 16 8 4 --mpa "$load" --steps "$steps" --dt "$dt"
      done
    done
    ;;
  labels)
    for load in 55 110; do
      for p in 1 8; do
        run_case "p$load-$p" cut 16 8 4 --mpa "$load" --panels "$p" --steps 8 --dt .0625
      done
      run_case "q$load-8" cut 16 8 8 --mpa "$load" --steps 8 --dt .0625
    done
    ;;
  short)
    run_case parent cut 16 8 4 --dt .125 --steps 2
    for load in 55 110; do
      for p in 1 8; do
        run_case "short$load-$p" cut 16 8 4 --mpa "$load" --panels "$p" --steps 4 --dt .125
      done
    done
    ;;
  finer)
    for load in 55 110; do
      run_case "t$load-32" cut 16 8 4 --mpa "$load" --steps 32 --dt .015625
    done
    ;;
  resolution)
    run_case fine110 cut 16 8 4 --mpa 110 --steps 32 --dt .015625 --ranks 2
    run_case fine55 cut 16 8 4 --mpa 55 --steps 64 --dt .0078125
    run_case finer110 cut 16 8 4 --mpa 110 --steps 64 --dt .0078125
    ;;
  stations)
    for load in 55 110; do
      for p in 1 8; do
        run_case "labels$load-$p" cut 16 8 4 --mpa "$load" --panels "$p" --steps 16 --dt .03125
      done
    done
    ;;
  split)
    run_case split cut 16 8 4 --clean --ranks 3
    run_case split110 cut 16 8 4 --steps 8 --dt .0625 --mpa 110 --ranks 3
    ;;
  serial)
    run_case repeat cut 16 8 4 --clean
    run_case repeat-retry cut 16 8 4 --retry
    run_case repeat-history cut 16 8 4 --steps 2
    run_case repeat-fd cut 16 8 4 --mpa 110 --fd
    ;;
  ranks)
    run_case slow-two cut 16 8 4 --clean --ranks 2
    run_case two cut 16 8 4 --mpa 110 --ranks 2 --fd
    run_case changed-ranks cut 16 8 4 --steps 2 --resume history --ranks 2
    run_case continued cut 16 8 4 --steps 4 --dt .125 --resume parent --ranks 2
    run_case parallel55 cut 16 8 4 --steps 8 --dt .0625 --ranks 2
    run_case parallel110 cut 16 8 4 --steps 8 --dt .0625 --mpa 110 --ranks 2
    ;;
  *) exit 2 ;;
esac
