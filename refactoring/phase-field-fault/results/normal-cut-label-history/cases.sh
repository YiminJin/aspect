#!/bin/bash
set -eu
g=$(realpath "$(dirname "$0")")
w=$(realpath "$1")
group=$2
band() {
  local name=$1
  shift
  python3 "$g/run.py" "$w" "$name" cut 16 8 4 "$@" || test -s "$w/$name/cost"
}
series() {
  local name=$1 load=$2 count=$3
  shift 3
  band "$name" --steps "$count" --dt "$(python3 -c "print(.5/$count)")" --mpa "$load" "$@"
}
case "$group" in
  warm)
    for a in 55 110; do series "warm$a" "$a" 8 --warm; done
    ;;
  new)
    band slow --clean --own
    band retry --retry --own
    band strong-clean --clean --mpa 110 --own
    band strong-retry --retry --mpa 110 --own
    series own55-8 55 8 --own
    series own55-32 55 32 --own
    series own55-16 55 16 --own
    series own110-8 110 8 --own
    series own110-16 110 16 --own
    ;;
  old)
    for a in 55 110; do
      for count in 8 32 16; do series "poly$a-$count" "$a" "$count"; done
    done
    ;;
  verify)
    for error in redistribute bad-check force weight flux lift; do
      band "$error" --clean --own --inject "$error"
    done
    band history --steps 2 --own
    band restart --steps 2 --own --resume history
    band fd --mpa 110 --own --fd
    band fd55 --own --fd
    ;;
  ranks)
    band split --own --clean --ranks 3
    band split-negative --own --clean --inject redistribute --ranks 3
    band repartition --steps 2 --resume history --ranks 2 --own
    series parallel 110 8 --ranks 2
    ;;
  interrupted)
    for a in 55 110; do
      series "poly$a-64" "$a" 64
      series "l$a-64" "$a" 8 --panels 1
    done
    series l110-512 110 8 --panels 8
    series l55-64-long 55 16 --panels 1
    series l110-512-long 110 16 --panels 8
    ;;
  comparison)
    for count in 2 8; do
      for rule in poly own; do
        args=()
        if [[ $rule == own ]]; then args=(--own); fi
        series "$rule-p$count" 55 8 --panels "$count" "${args[@]}"
      done
    done
    for rule in poly own; do
      args=()
      if [[ $rule == own ]]; then args=(--own); fi
      python3 "$g/run.py" "$w" "$rule-q8" cut 16 8 8 --steps 8 --dt .0625 "${args[@]}"
      python3 "$g/run.py" "$w" "$rule-n32" cut 32 8 4 --steps 8 --dt .0625 "${args[@]}"
    done
    ;;
  mesh)
    for a in 55 110; do
      for n in 16 32 48 64; do
        python3 "$g/run.py" "$w" "mesh$a-$n" cut "$n" 8 4 --mpa "$a" --own
      done
    done
    ;;
  *) exit 2 ;;
esac
