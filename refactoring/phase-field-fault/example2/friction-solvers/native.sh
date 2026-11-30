#!/usr/bin/env bash
# Run from the worktree root. Supply the installed executable, matching
# growing_fault_checks plugin, and a fresh destination for the four runs.
set -eu -o pipefail
aspect=$(realpath "$1")
plugin=$(realpath "$2")
mkdir "$3"
work=$(realpath "$3")
seed=$(realpath benchmarks/growing_fault/growing_seed.prm)
export DEAL_II_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1

for method in 'safeguarded Newton' 'lagged state'; do
  for case in cold active; do
    run="$work/${method%% *}-$case"
    mkdir "$run"
    cat >"$run/case.prm" <<EOF
include $seed
set Output directory = $run/output
subsection Solver parameters
  set Growing fault friction solver = $method
end
EOF
    if [[ $case == cold ]]; then
      cat >>"$run/case.prm" <<EOF
subsection Material model
  subsection Phase field fault
    set Reference friction coefficient = .9
  end
end
EOF
      checker=(benchmarks/growing_fault/check_section_publication.py "$run/output")
    else
      cat >>"$run/case.prm" <<EOF
set End time = .015
set Additional shared libraries = $plugin
subsection Time stepping
  set List of model names = convection time step, check returned midpoint
end
EOF
      checker=(benchmarks/growing_fault/check_history.py "$run/output" --active-phase)
    fi
    "$aspect" "$run/case.prm" >"$run/stdout" 2>&1
    python3 "${checker[@]}" | tee "$run/check.log"
  done
done
