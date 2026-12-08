#!/usr/bin/env bash
# Run at checkout root. Supply the executable, growing DSO, formed-band DSO,
# fresh destination and MPI launcher. Each rank uses one computational thread.
set -euo pipefail
exe=$(realpath "$1")
growing=$(realpath "$2")
formed=$(realpath "$3")
out=$(realpath -m "$4")
mpi=$(realpath "$(command -v "$5")")
mkdir "$out"
export ASPECT_SOURCE_DIR="$PWD" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 DEAL_II_NUM_THREADS=1
bench=benchmarks/growing_fault
python3 -B "$bench/check_newton_iteration_limit.py" "$exe" "$out/limit" > "$out/limit.log"
python3 -B "$bench/check_newton_correction.py" "$exe" "$growing" "$out/oracle" --mpiexec "$mpi" > "$out/oracle.log"
python3 -B "$bench/check_stage_constraints.py" "$exe" "$growing" "$out/constraints" --mpiexec "$mpi" > "$out/constraints.log"
python3 -B refactoring/phase-field-fault/results/transport-all-faults/lifecycle.py "$exe" "$growing" "$out/lifecycle" --ranks 2 --mpiexec "$mpi" > "$out/lifecycle.log"
python3 -B "$bench/check_repairs.py" "$exe" "$growing" "$out/friction" friction --mpiexec "$mpi" > "$out/friction.log"
for ranks in 1 2; do
    for solver in direct 'distributed Krylov'; do
        label="${solver%% *}-$ranks"
        python3 -B "$bench/check_linear_backends.py" run "$exe" "$out/seed-$label" \
            --case seed --solver "$solver" --steps 3 --ranks "$ranks" --mpiexec "$mpi"
        PYTHONPATH="$bench" python3 -B - "$out/seed-$label/output" > "$out/work-$label.log" <<'PYTHON'
import json
from pathlib import Path
import sys
from check_section_publication import check
output = Path(sys.argv[1])
parameters = json.loads((output / 'parameters.json').read_text())
coefficient = float(parameters['Material model']['Phase field fault']['Reference friction coefficient']['value'])
check(output, coefficient)
PYTHON
    done
    python3 -B "$bench/check_linear_backends.py" compare "$out/seed-direct-$ranks/output" \
        "$out/seed-distributed-$ranks/output" > "$out/backend-$ranks.csv"
done
for solver in direct distributed; do
    python3 -B "$bench/check_linear_backends.py" compare "$out/seed-$solver-1/output" \
        "$out/seed-$solver-2/output" > "$out/ranks-$solver.csv"
done
python3 -B "$bench/formed_reduction/run.py" "$exe" "$formed" "$out/uniform-1" --case uniform --mesh 4 4 --dt .025 --end .05
PYTHONPATH="$bench/formed_reduction" python3 -B - "$out/uniform-1" > "$out/formed.csv" <<'PY'
import csv
from pathlib import Path
import sys
from check import measure
rows = measure(Path(sys.argv[1]))
writer = csv.DictWriter(sys.stdout, fieldnames=rows[0], lineterminator='\n')
writer.writeheader()
writer.writerows(rows)
PY
# Use the release test decks and their filters. The benchmark DSO includes
# the observer implementation also built by tests/growing_fault.cc.
for name in growing_fault_phase_prediction growing_fault_startup_retry; do
    dir="$out/$name"
    mkdir "$dir"
    sed -e "s|@SOURCE_DIR@|$PWD/tests|g" -e "s|./libgrowing_fault.so|$growing|g" "tests/$name.prm" > "$dir/case.prm"
    echo "set Output directory = output-$name" >> "$dir/case.prm"
    if [[ $name == growing_fault_phase_prediction ]]; then
        (cd "$dir" && "$mpi" -np 2 "$exe" case.prm >log 2>&1 && python3 -B "$ASPECT_SOURCE_DIR/tests/$name.sh")
    else
        if (cd "$dir" && "$exe" case.prm >log 2>&1); then exit 1; fi
        python3 -B "tests/$name.sh" < "$dir/log"
        test -z "$(find "$dir/output-$name" -name 'balance-*.csv' -print -quit)"
    fi
done
