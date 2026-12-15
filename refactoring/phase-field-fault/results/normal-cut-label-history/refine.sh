#!/bin/bash
# Control for interpolation at identical physical abscissae. Three Q8
# panels on each of eight edges match the 24 active bulk columns exactly.
set -eu
g=$(realpath "$(dirname "$0")")
w=$(realpath "$1")
case $2 in
  matched)
    for rule in poly own; do
      args=()
      if [[ $rule == own ]]; then args=(--own); fi
      python3 "$g/run.py" "$w" "$rule-match" cut 32 8 8 --steps 4 --dt .125 --panels 3 "${args[@]}"
    done
    ;;
  extra)
    python3 "$g/run.py" "$w" own110-32 cut 16 8 4 --steps 32 --dt .015625 --mpa 110 --own
    python3 "$g/run.py" "$w" own55-64 cut 16 8 4 --steps 64 --dt .0078125 --own
    ;;
  parallel)
    python3 "$g/run.py" "$w" parallel32 cut 16 8 4 --steps 32 --dt .015625 --mpa 110 --ranks 2
    ;;
  *) exit 2 ;;
esac
