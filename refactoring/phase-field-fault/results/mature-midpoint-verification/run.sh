#!/usr/bin/env bash
# Fresh one-/two-rank runs using the executable and matching plugins.
set -eu
root=$(cd "$(dirname "$0")/../../../.." && pwd)
exe=$(realpath "$1")
bulk=$(realpath "$2")
layered=$(realpath "$3")
fixed=$(realpath "$4")
work=$(realpath -m "$5")
mkdir "$work"
export ASPECT_SOURCE_DIR="$root"
export OMP_NUM_THREADS=1 DEAL_II_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python3 "$root/benchmarks/fixed_fault/bulk_stokes_patch/run.py" "$exe" "$bulk" "$work/bulk" --ranks 1 2
for n in 1 2; do
  for case in labels homogeneous historical; do
    d="$work/$case-$n"
    mkdir "$d"
    case "$case" in
      labels)
        plugin=$layered
        input=$root/benchmarks/layered_moving_fault/layered.prm
        ;;
      homogeneous)
        plugin=$fixed
        input=$root/tests/fixed_fault.prm
        ;;
      historical)
        plugin=$fixed
        input=$root/benchmarks/fixed_fault/homogeneous_donor.prm
        ;;
    esac
    cat > "$d/case.prm" <<EOF
include $input
set Additional shared libraries = $plugin
set Output directory = $d
EOF
    if [[ $case = historical ]]; then
      cat >> "$d/case.prm" <<'EOF'
set End time = .0125
subsection Postprocess
  set List of postprocessors = fixed fault probe
  subsection Fixed fault probe
    set Compare homogeneous reference = false
  end
end
EOF
    fi
    mpirun -np "$n" "$exe" "$d/case.prm" > "$d/log" 2>&1
    if [[ $case = labels ]]; then
      "$root/tests/layered_moving_fault.sh" --directory "$d" --verbose
    fi
  done
done
python3 "$(dirname "$0")/replay.py" "$work" "$work/pulse.png"
