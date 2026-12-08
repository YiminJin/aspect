#!/usr/bin/env bash
# Reproduce the strict two-cell startup. GNU/Linux x86-64, libstdc++, GDB and
# Release executables with the ordinary symbol table. Run at the checkout root.
set -euo pipefail
baseline=$(realpath "$1")
candidate=$(realpath "$2")
plugin=$(realpath "$3")
out=$(realpath -m "$4")
# Compare two versions of the shared driver with "unchanged" and, if supplied,
# use a candidate parcel plugin built against that executable's headers.
comparison=${5:-restore}
candidate_plugin=$(realpath "${6:-$plugin}")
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
break *_ZN6aspect19FaultStokesCouplingILi2EE11accept_stepERN6dealii16TrilinosWrappers3MPI11BlockVectorE
commands
silent
printf "Mature endpoint publication\n"
continue
end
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
GDB
if [[ $comparison == unchanged ]]; then
    cat >> "$out/trace.gdb" <<'GDB'
# The common merit operation receives four doubles through its this pointer.
break *_ZNK6aspect11FaultNewton8Residual5meritEv
commands
silent
set $norms = (double *)$rdi
printf "Residual sample %.17g %.17g %.17g %.17g\n", $norms[0], $norms[1], $norms[2], $norms[3]
continue
end
GDB
fi
echo run >> "$out/trace.gdb"
for side in baseline candidate; do
    exe=$baseline
    dso=$plugin
    if [[ $side == candidate ]]; then exe=$candidate; dso=$candidate_plugin; fi
    mkdir "$out/$side"
    cp "$out/mature-mixed/input.prm" "$out/$side/input.prm"
    echo 'set Nonlinear solver scheme = single Advection, iterated Newton Stokes' >> "$out/$side/input.prm"
    echo "set Additional shared libraries = $dso" >> "$out/$side/input.prm"
    echo "set Output directory = $out/$side/output" >> "$out/$side/input.prm"
    DEBUGINFOD_URLS='' gdb -nx -q --batch -x "$out/trace.gdb" --args "$exe" "$out/$side/input.prm" > "$out/$side/log" 2>&1
done
python3 -B - "$out" "$comparison" <<'PY'
from pathlib import Path
import re
import sys
out = Path(sys.argv[1])
events = {}
samples = {}
for side in ('baseline', 'candidate'):
    folder = out/side
    log = (folder/'log').read_text()
    assert 'nonlinear solver in the current timestep failed to converge' in log
    assert 'Mature endpoint publication' not in log
    assert not (folder/'output/statistics').exists()
    assert not list((folder/'output').glob('mixed-wall-*.csv'))
    assert not list((folder/'output').glob('fault-labels-*.txt'))
    events[side] = re.findall(r'^(?:\s*(Coupled fault Newton [^\n]+)|(Installed 2 rates [^\n]+)|(Stokes assembly))$',
                              log, re.M)
    samples[side] = re.findall(r'^Residual sample (.*)$',log,re.M)
    print(side, 'native assemblies', sum(bool(record[2]) for record in events[side]))
before, after = events['baseline'], events['candidate']
if sys.argv[2] == 'unchanged':
    from itertools import zip_longest
    for name,old_trace,new_trace in [('native event',before,after),
                                     ('residual sample',samples['baseline'],samples['candidate'])]:
        for index,(old,new) in enumerate(zip_longest(old_trace,new_trace)):
            assert old == new, f'First differing {name} {index}: {old} vs {new}'
    assert sum(bool(record[2]) for record in before) == 597
    retained = [i for i,record in enumerate(before) if record[0]]
    assert len(retained) == 43
    last = retained[-1]
    # Twenty-five trial pairs followed by the retained pair and its assembly.
    assert len(before[last+1:]) == 2 * (25+1)
    assert before[-2:] == before[last-2:last]
    tail = (out/'baseline/log').read_text().split('Coupled fault Newton 42:')[-1]
    blocks = tail.split('Installed 2 rates')
    def norm_pairs(block):
        return [float(v) for v in re.findall(r'^Residual sample (.*)$',block,re.M)[-1].split()]
    def merit(norms):
        bulk, bulk_target, section, section_target = norms
        return max(bulk/bulk_target,section/section_target)
    retained_merit = merit(norm_pairs(blocks[0]))
    for cut,block in enumerate(blocks[1:-1]):
        fraction = 2.**-cut
        norms = norm_pairs(block)
        threshold = (1.-1.e-4*fraction)*retained_merit
        assert merit(norms) > threshold
        if cut in (0,24):
            print(f'Cut {cut}: bulk {norms[0]:.17g}, section {norms[2]:.17g}, '
                  f'merit {merit(norms):.17g}, allowed {threshold:.17g}.')
    print(before[last][0])
    print('Restored',before[-2][1].removeprefix('Installed '),'after the 25 rejected trial fractions.')
    print('Every rate pair, Stokes assembly and retained residual matched. Endpoint publications: 0.')
    sys.exit()
assert sys.argv[2] == 'restore'
# In the historical comparison only the shared driver restored its retained
# mechanical fields after exhausting the search.
assert before and after[:-2] == before
last_current = max(i for i, record in enumerate(before) if record[0])
assert len(before[last_current+1:]) == 2 * 25
assert after[-2:] == before[last_current-2:last_current]
print(before[last_current][0])
print('Restored', after[-2][1].removeprefix('Installed '), 'after the 25 rejected trial fractions.')
PY
