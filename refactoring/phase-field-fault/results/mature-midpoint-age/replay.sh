#!/usr/bin/env bash
# From the worktree root, supply a matching executable and plugins for each revision.
set -eu
parent=$(realpath "$1")
spatial=$(realpath "$2")
candidate=$(realpath "$3")
out=$(realpath -m "$4")
result=$(realpath -m "$5")
mkdir "$out"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 DEAL_II_NUM_THREADS=1 MKL_NUM_THREADS=1
export MPLCONFIGDIR="${TMPDIR:-/tmp}/mpl-mature-age"
patch=benchmarks/fixed_fault/midpoint_age
pilot=benchmarks/growing_fault/nodal_friction

run_patch() {
  local sdk=$1 name=$2
  shift 2
  python3 -B "$patch/run.py" "$sdk/aspect-release" "$sdk/patch/libmature_age_patch.release.so" "$out/$name" "$@"
}

for rev in incoming spatial midpoint; do
  case $rev in
    incoming) sdk=$parent ;;
    spatial) sdk=$spatial ;;
    midpoint) sdk=$candidate ;;
  esac
  run_patch "$sdk" "balanced-$rev" --balanced "$sdk/bp3/libbp3_qd.release.so"
  name=bp3-$rev
  if [[ $rev == midpoint ]]; then name=bp3-mixed; fi
  run_patch "$sdk" "$name" --balanced "$sdk/bp3/libbp3_qd.release.so" --mixed-ages --dt 5
done
for dt in 10 5 2.5 1.25 .3125 .078125; do
  tag=$(printf '%g' "$dt")
  run_patch "$parent" "incoming-h$tag" --dt "$dt"
  if [[ $dt != .078125 ]]; then run_patch "$candidate" "midpoint-h$tag" --dt "$dt"; fi
done
run_patch "$spatial" spatial-h5 --dt 5
run_patch "$candidate" midpoint-picard --dt 5 --picard
run_patch "$candidate" midpoint-refined-r2 --dt 5 --refinements 1 --ranks 2
python3 -B "$patch/check.py" "$out" "$result"

for rev in parent spatial midpoint; do
  case $rev in
    parent) sdk=$parent ;;
    spatial) sdk=$spatial ;;
    midpoint) sdk=$candidate ;;
  esac
  for n in 1 2; do
    d="$out/signed-$rev-$n"
    python3 -B "$pilot/run.py" "$sdk/aspect-release" "$sdk/pilot/libnodal_pilot.release.so" "$d" \
      --mode signed-rsf --sense 1 --speed 0 --duration .01 --order 6 --cells 64 --ranks "$n" --solver 'distributed Krylov'
    args=()
    if [[ $n == 2 ]]; then args=(--compare "$out/signed-$rev-1"); fi
    python3 -B "$pilot/check_finite_slip.py" "$d" 0 "$out/work-$rev-$n" --rsf "${args[@]}"
  done
done
cmp "$out/balanced-incoming/output/age-patch.csv" "$out/balanced-spatial/output/age-patch.csv"
cmp "$out/incoming-h5/output/age-patch.csv" "$out/spatial-h5/output/age-patch.csv"
for n in 1 2; do
  for rev in spatial midpoint; do
    for field in nodes-1.csv ages-1.csv; do
      cmp "$out/signed-parent-$n/output/$field" "$out/signed-$rev-$n/output/$field"
    done
  done
done
