#!/bin/bash
# Compare the installed stage-aware column reservoir with its pre-change accepted history.
set -euo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 DEAL_II_NUM_THREADS=1
root=$(cd "$(dirname "$0")/../../../.." && pwd)
prefix=$(realpath "${PREFIX:-$root/build-stress-inputs/install}")
baseline=$(realpath "${BASELINE:-$root/build-formed-mechanics/final/moving/output-layered_moving_fault}")
work=$(realpath -m "${WORK:-$root/build-stress-inputs/layered-replay}")
test -f "$baseline/material-2-surface-0.csv"
mkdir -p "$(dirname "$work")"
mkdir "$work"
export ASPECT_SOURCE_DIR=$prefix

cmake -S "$prefix/benchmarks/layered_moving_fault" -B "$work/plugin" -DAspect_DIR="$prefix/lib/cmake/Aspect"
cmake --build "$work/plugin" -j1
cd "$work"
cat > case.prm <<PRM
include $prefix/benchmarks/layered_moving_fault/layered.prm
set Additional shared libraries = $work/plugin/liblayered_moving_fault.release.so
set Output directory = output-layered_moving_fault
PRM
"$prefix/bin/aspect-release" case.prm >run.log 2>&1
python3 "$root/tests/layered_moving_fault.sh"
PYTHONPATH="$root/benchmarks/layered_moving_fault" python3 -B - "$baseline" <<'PY'
import csv
from pathlib import Path
import sys
from check_vertex_file import check_frame
from check_review import check_wall_loading

output = Path('output-layered_moving_fault')
baseline = Path(sys.argv[1])
for step in range(3):
    check_frame(output, baseline, step, 0.)
    for name in (f'background-{step}.csv', f'load-{step}.txt'):
        if (output/name).read_bytes() != (baseline/name).read_bytes():
            raise ValueError(f'{name} differs from the accepted baseline')
name = 'layered-background.csv'
if (output/name).read_bytes() != (baseline/name).read_bytes():
    raise ValueError('Column history or stage inflow call count changed')
with (output/name).open() as stream:
    print('Accepted column time and inflow calls', [(r['time'], r['inflow_calls']) for r in csv.DictReader(stream)])
check_wall_loading(output, 2., 2.)
PY
