#!/bin/bash
# The historical checker retains a nonzero exit for a failed rank comparison.
set -euo pipefail
here=$(realpath "$(dirname "$0")")
results=$(dirname "$here")
r=$results/overnight-4b-to-6/4b
p=$results/moving-profiles
export PYTHONPATH=$PWD/benchmarks/growing_fault/nodal_friction:$p/production:$p:$results/equation-contracts:$r
w=$(realpath "$1")
python3 "$here/rank_load.py" "$w" > "$w/overlap.log" 2>&1
bash "$r/pair.sh" "$w" overlap ov64
test "$(cat "$w/ov64-1.exit")" == 0
sed '/^python3 .*repeat/,$d' "$r/extra.sh" | sed "s|^here=.*|here=$r|" > "$w/common.sh"
bash "$w/common.sh" "$w"

# Keep both independent Krylov runs with serial constrained load, then
# assemble pressure or both mechanical blocks locally before the scatter.
python3 "$here/rank_variants.py" "$w" same > "$w/same.log" 2>&1
python3 "$here/rank_variants.py" "$w" element > "$w/element.log" 2>&1
for variant in rhs pressure local; do
  for n in 1 2; do
    c=$w/$variant-$n
    mkdir "$c"
    exe=$w/element/aspect-release
    if [[ $variant == pressure ]]; then touch "$c/pressure-only"; fi
    if [[ $variant == rhs ]]; then
      exe=$w/same/aspect-release
      awk 'NR==FNR {load[$1]=$7;next} {print $5,$3,load[$4]}' \
          "$w/ov64-1/load-0.txt" "$w/ov64-1/keys-0.txt" > "$c/serial-load.txt"
    fi
    sed "s|$w/ov64-$n/output|$c/output|" "$w/ov64-$n/case.prm" > "$c/case.prm"
    (cd "$c" && mpirun -np "$n" "$exe" case.prm >log 2>&1)
    flags=()
    if [[ $n == 2 ]]; then flags=(--compare "$w/$variant-1"); fi
    code=0
    python3 "$r/step.py" "$exe" "$PWD/build-handoff/final/pilot/libnodal_pilot.release.so" \
        "$c" --ranks "$n" --check-only "${flags[@]}" || code=$?
    echo "$code" > "$c.exit"
    test -f "$c/checks/$variant-$n-metrics.csv"
  done
done
python3 "$here/ranks.py" "$w"
