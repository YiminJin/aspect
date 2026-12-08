#!/usr/bin/env bash
# Reproduce the strict two-cell startup. GNU/Linux x86-64, libstdc++, GDB and
# Release executables with the ordinary symbol table. Run at the checkout root.
set -euo pipefail
baseline=$(realpath "$1")
candidate=$(realpath "$2")
plugin=$(realpath "$3")
out=$(realpath -m "$4")
mkdir "$out"
export ASPECT_SOURCE_DIR="$PWD" DEAL_II_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
PYTHONPATH=benchmarks/growing_fault/transport python3 -B - "$baseline" "$plugin" "$out" <<'PY'
from pathlib import Path
from types import SimpleNamespace
import sys
from mixed_wall import launch
exe, plugin, out = map(Path, sys.argv[1:])
try:
    launch(SimpleNamespace(aspect=exe, plugin=plugin, directory=out), 'mature', 'mixed')
except ValueError:
    assert 'nonlinear solver in the current timestep failed to converge' in (out/'mature-mixed/log').read_text()
PY
cat > "$out/trace.gdb" <<'GDB'
set pagination off
set confirm off
set auto-solib-add off
set debuginfod enabled off
break *_ZN6aspect9SimulatorILi2EE22assemble_stokes_systemEv
commands
silent
printf "Stokes assembly\n"
continue
end
# this, the FE iterate and the std::vector<double> reference are the three
# arguments. On this ABI rdx points to the vector's begin/end/capacity.
break *_ZN6aspect19FaultStokesCouplingILi2EE16set_newton_ratesERKN6dealii16TrilinosWrappers3MPI11BlockVectorERKSt6vectorIdSaIdEE
commands
silent
set $data = *(double **)$rdx
set $end = *((double **)$rdx+1)
printf "Installed %ld rates %.17g %.17g\n", $end - $data, $data[0], $data[1]
continue
end
run
GDB
for side in baseline candidate; do
    exe=$baseline
    if [[ $side == candidate ]]; then exe=$candidate; fi
    mkdir "$out/$side"
    cp "$out/mature-mixed/input.prm" "$out/$side/input.prm"
    echo 'set Nonlinear solver scheme = single Advection, iterated Newton Stokes' >> "$out/$side/input.prm"
    echo "set Output directory = $out/$side/output" >> "$out/$side/input.prm"
    DEBUGINFOD_URLS='' gdb -nx -q --batch -x "$out/trace.gdb" --args "$exe" "$out/$side/input.prm" > "$out/$side/log" 2>&1
done
python3 -B - "$out" <<'PY'
from pathlib import Path
import re
import sys
out = Path(sys.argv[1])
events = {}
for side in ('baseline', 'candidate'):
    folder = out/side
    log = (folder/'log').read_text()
    assert 'nonlinear solver in the current timestep failed to converge' in log
    assert not (folder/'output/statistics').exists()
    assert not list((folder/'output').glob('mixed-wall-*.csv'))
    assert not list((folder/'output').glob('fault-labels-*.txt'))
    events[side] = re.findall(r'^(?:\s*(Coupled fault Newton [^\n]+)|(Installed 2 rates [^\n]+)|(Stokes assembly))$',
                              log, re.M)
    print(side, 'native assemblies', sum(bool(record[2]) for record in events[side]))
# Compare every installed rate pair, physical residual and assembly up to the
# decision to abandon the search. Only the candidate then reloads its base.
before, after = events['baseline'], events['candidate']
assert before and after[:-2] == before
last_current = max(i for i, record in enumerate(before) if record[0])
assert len(before[last_current+1:]) == 2 * 25
assert after[-2:] == before[last_current-2:last_current]
print(before[last_current][0])
print('Restored', after[-2][1].removeprefix('Installed '), 'after the 25 rejected trial fractions.')
PY
