#!/bin/bash
# Keep the first executable for the baseline, and the relink for all candidate cases.
set -eu
w=$(realpath "$1")
g=$(realpath "$(dirname "$0")"/../../equation-contracts)
e=$(dirname "$g")
hand=$e/phase-handoff-and-history
three=$e/moving-profiles
sdk=$PWD/build-handoff/final
prefix=$w/final
export PYTHONPATH=$g:$e/stationary-sections:$e/transverse-mechanics
if [[ $2 == baseline ]]; then
  python3 -Bu "$e/solver-ownership/check_history.py" "$sdk" "$sdk/ctest" "$w/prod/plus/case.prm" "$w/baseline" > "$w/baseline.log" 2>&1
elif [[ $2 == controls ]]; then
  # Same control arguments as Stage 4A, with the candidate executor.
  source <(sed -n '/^out=\$w\/final/,$p' "$g/mechanics.sh")
  run_check prescribed "$fixed/coupled_newton/check_prescribed.py" "$prefix" "$probe" "$sdk/bp/libbp3_qd.release.so" "$layered" "$retry" "$dest/prescribed"
elif [[ $2 == ctest ]]; then
  source <(sed -n '/^mkdir -p "\$w\/checks"/,/^tail -9/p' "$g/mechanics.sh")
else
  source <(sed -n '/^for n in 1 2; do/,/^tail -3/p' "$g/mechanics.sh")
  bash "$three/production/controls.sh" "$prefix" "$w/post" > "$w/post.log" 2>&1
  for dir in plus plus-2 mirror retry sharp/dashpot-r{1,2} sharp/moving-r{1,2}; do
    for file in "$w/prod/$dir/output/"*.csv; do
      cmp "$file" "$w/post/$dir/output/$(basename "$file")"
    done
  done
  cmp "$w"/{prod,post}/sharp/check-status
fi
