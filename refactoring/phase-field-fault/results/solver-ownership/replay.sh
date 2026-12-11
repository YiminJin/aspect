#!/usr/bin/env bash
# Run from the worktree root, with the Release build's MPI on PATH.
set -eu
sdk=$(realpath "$1")   # Executable and matching benchmark plugin builds
out=$(realpath -m "$2")
mkdir "$out"
export ASPECT_SOURCE_DIR=$PWD
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 DEAL_II_NUM_THREADS=1 MKL_NUM_THREADS=1
exe=$sdk/aspect-release
patch=benchmarks/fixed_fault/midpoint_patch
pilot=benchmarks/growing_fault/nodal_friction
plugin=$sdk/pilot/libnodal_pilot.release.so
"$exe" --test > "$out/unit.log" 2>&1
python3 -B "$patch/check.py" "$exe" "$sdk/patch/libmature_midpoint_patch.release.so" "$out/patch" --export-only
for method in Newton Picard; do
  for n in 1 2; do
    code=0
    python3 -B "$patch/check.py" "$exe" "$sdk/patch/libmature_midpoint_patch.release.so" "$out/patch" \
      --inspect --methods "$method" --ranks "$n" > "$out/patch-$method-$n.log" 2>&1 || code=$?
    echo "patch $method $n $code" >> "$out/check-status"
    if [[ $code != 0 ]]; then
      rg -q -F 'published_Pa at cell=0_2:00, component=0, basis=0:' "$out/patch-$method-$n.log"
    fi
  done
done

for method in Picard Newton; do
  scheme='single Advection, iterated Stokes'
  if [[ $method == Newton ]]; then scheme='single Advection, iterated Newton Stokes'; fi
  d=$out/filtered-$method
  mkdir "$d"
  cat > "$d/run.prm" <<EOF
include $PWD/benchmarks/fixed_fault/fixed_fault.prm
set Nonlinear solver scheme = $scheme
set Additional shared libraries = $sdk/section/libmature_newton_probe.release.so
set Output directory = $d/output
subsection Material model
  subsection Phase field fault
    set Normal traction filter length = .2
    set Record section tractions = true
  end
end
subsection Postprocess
  set List of postprocessors = accepted section tractions
end
EOF
  "$exe" "$d/run.prm" > "$d/log" 2>&1
done

for n in 1 2; do
  python3 -B "$pilot/run.py" "$exe" "$plugin" "$out/A-$n" --mode operator --ranks "$n"
done
mkdir "$out/measures"
PYTHONPATH=$pilot python3 -B -c 'from check import operator; from pathlib import Path; import sys; p=Path(sys.argv[1]); operator(p,p/"measures")' "$out"
python3 -B "$pilot/run.py" "$exe" "$plugin" "$out/dashpot" --mode static --cells 32 --ranks 1
for spec in 'stationary 64 0' 'moving64 64 6' 'moving128 128 6'; do
  read -r name cells speed <<< "$spec"
  for n in 1 2; do
    d=$out/$name-r$n
    python3 -B "$pilot/run.py" "$exe" "$plugin" "$d" --mode signed-rsf --sense 1 --speed "$speed" \
      --duration .01 --order 6 --cells "$cells" --ranks "$n" --solver 'distributed Krylov'
    args=()
    if [[ $n == 2 ]]; then args=(--compare "$out/$name-r1"); fi
    code=0
    python3 -B "$pilot/check_finite_slip.py" "$d" "$speed" "$out/measures/$name-r$n" --rsf "${args[@]}" \
      > "$d/check.log" 2>&1 || code=$?
    echo "$name $n $code" >> "$out/check-status"
    if [[ $speed == 0 ]]; then test "$code" = 0; else test "$code" = 1; fi
  done
done
