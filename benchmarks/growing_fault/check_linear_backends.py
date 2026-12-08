"""Run an ordinary growing-fault input or compare accepted frames from two linear solvers."""
import argparse
from collections import defaultdict
import csv
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import time

import numpy as np

from compare import compare_values, plane_tolerances, rows
from timestep.frames import field_names

BENCH = Path(__file__).resolve().parent
sys.path.insert(0, str(BENCH.parent/'granite_fault_growth'))
from check_remesh_history import assert_bounded
CASES = {'seed': BENCH/'growing_seed.prm', 'remesh': BENCH/'loaded_remesh.prm',
         'granite': BENCH.parent/'granite_fault_growth/granite_krylov_startup.prm'}


def parameter_text(path):
    """Resolve each include relative to its declaring benchmark file."""
    return re.sub(r'^\s*include\s+([^\s#]+).*$', lambda m: parameter_text(path.parent/m[1]),
                  path.read_text(), flags=re.MULTILINE)


def run(args):
    directory = args.destination.resolve()
    directory.mkdir(parents=True, exist_ok=False)
    prm = parameter_text(CASES[args.case])
    if args.case == 'seed':
        prm += f"""
set End time = {args.steps*.005}
subsection Geometry model
  subsection Box
    set X repetitions = {args.nx}
    set Y repetitions = {args.nx//2}
  end
end
"""
    if args.case == 'granite':
        prm += f'\nset End time = {args.steps*7.5e-6}\n'
    if args.solver != 'previous':
        prm += f'\nsubsection Solver parameters\n set Growing fault linear solver = {args.solver}\nend\n'
    if args.plugin:
        prm += f'\nset Additional shared libraries = {args.plugin.resolve()}\n'
    if args.case == 'remesh' and not args.plugin:
        raise ValueError('The remesh fixture requires the growing remesh history observer')
    prm += f'\nset Output directory = {directory/"output"}\n'
    (directory/'input.prm').write_text(prm)
    env = dict(os.environ, OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', DEAL_II_NUM_THREADS='1')
    command = [str(args.aspect.resolve()), 'input.prm']
    if args.ranks > 1:
        command = [args.mpiexec, '-np', str(args.ranks), *command]
    start = time.monotonic()
    with (directory/'log').open('w') as log, (directory/'timing.csv').open('w') as times:
        writer = csv.writer(times)
        writer.writerow(['elapsed_s','operation'])
        with subprocess.Popen(command, cwd=directory, env=env, text=True, stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT) as process:
            for line in process.stdout:
                log.write(line)
                log.flush()
                if any(s in line for s in ('*** Timestep', 'Growing fault native section and point history',
                                           'Number of active cells:', 'Growing fault midpoint')):
                    writer.writerow([time.monotonic()-start, line.strip()])
                    times.flush()
            if process.wait():
                raise SystemExit(f'{args.case} failed; see {directory}/log')
        writer.writerow([time.monotonic()-start,'exit'])

    # ASPECT may exit successfully under another termination criterion. Verify
    # the physical clocks and the native shards actually published by this run.
    output = directory/'output'
    steps = 3 if args.case == 'remesh' else args.steps
    interval = 7.5e-6 if args.case == 'granite' else .005
    balances = rows(output.glob('balance-*.csv'), ('step',))
    if set(balances) != {(step,) for step in range(1, steps+1)}:
        raise ValueError(f'{output}: unexpected set of accepted intervals')
    for step in range(steps+1):
        if step and not math.isclose(float(balances[step,]['time']), step*interval, rel_tol=0., abs_tol=1e-15):
            raise ValueError(f'{output}: wrong endpoint at step {step}')
        for kind in ('points', 'fields'):
            shards = {path.name for path in output.glob(f'{kind}-{step:04}-r*.csv')}
            if shards != {f'{kind}-{step:04}-r{rank}.csv' for rank in range(args.ranks)}:
                raise ValueError(f'{output}: missing or extra {kind} rank shard at step {step}')


def compare(first, second, *, restart_step=None):
    """Key by physical identity. Use the frozen operator/energy budgets for native output."""
    clocks = sorted(p.stem.split('-')[1] for p in first.glob('balance-*.csv'))
    if restart_step is not None:
        clocks = [clock for clock in clocks if int(clock) >= restart_step]
    if not clocks or clocks != sorted(p.stem.split('-')[1] for p in second.glob('balance-*.csv')):
        raise ValueError('Accepted clocks differ or are empty')
    names = field_names(first)
    if names != field_names(second):
        raise ValueError('Exported component identities differ')
    phase_name = json.loads((first/'parameters.json').read_text())['Phase field']['Phase composition']['value'] or 'phase_field'
    phase_component = names.index(phase_name)
    mechanical_tolerance = float(json.loads((first/'parameters.json').read_text())['Nonlinear solver tolerance']['value'])
    defects = {}
    failures = []

    def check(a, b, name, atol, rtol):
        try:
            return compare_values(a, b, name, atol, rtol)
        except ValueError as error:
            failures.append(f'{clock} {table}: {error}')
            return float('inf')

    for clock in clocks if restart_step is not None else ['0000', *clocks]:
        tables = [('points', ('cell','q')), ('sections', ('section',)),
                  ('fields', ('cell','component','local')), ('balance', ('step',))]
        for table, keys in tables:
            if table == 'balance' and clock == '0000':
                continue
            pattern = f'{table}-{clock}*.csv'
            a,b = (rows(d.glob(pattern), keys) for d in (first, second))
            if table == 'fields':
                for records in (a,b):
                    patches = defaultdict(dict)
                    for (cell,component,index), value in records.items():
                        if component == phase_component:
                            patches[cell][index] = float(value['value'])
                    if not patches:
                        raise ValueError('Missing accepted phase')
                    for cell, patch in patches.items():
                        if sorted(patch) != list(range(9)):
                            raise ValueError(f'Incomplete Q2 patch on {cell}')
                        assert_bounded(np.array([patch[i] for i in range(9)]).reshape(3,3))
            for name in next(iter(a.values())):
                if name in keys:
                    continue
                if table == 'points':
                    atol = (1e-6 if name.startswith('tau') else 1e-9 if name=='phi' else
                            1e-10 if name.startswith(('A','signed','absolute')) else 1e-14)
                    rtol = 1e-7 if atol>=1e-10 else 0.
                elif table == 'sections':
                    atol,rtol = ((0.,0.) if name=='formed' else (1e-11,1e-7) if name=='V' else
                                 (1e-6,1e-7) if name=='force' else plane_tolerances(name))
                elif table == 'fields':
                    # Use the signed FE budgets of the 18-strip frame comparison.
                    # Same-solver retry/restart additionally checks every coefficient
                    # with the tighter identity budget in compare.continuation.
                    for component in sorted({k[1] for k in a}):
                        x,y = ({k:r for k,r in t.items() if k[1]==component} for t in (a,b))
                        atol = {'velocity_x':1e-10, 'velocity_y':1e-10,
                                'pressure':1e-6, 'phase_field':1e-9}.get(names[component],1e-12)
                        difference = check(x,y,name,atol,1e-7)
                        key = (table,f'component {component}')
                        defects[key] = max(defects.get(key,0.), difference)
                    continue
                elif name == 'iterations':
                    continue  # Nonlinear effort is measured separately.
                elif name in ('mechanical_residual','phase_KKT','adjoint_error'):
                    bound = {'mechanical_residual':mechanical_tolerance,'phase_KKT':1e-7,'adjoint_error':1e-12}[name]
                    if any(not abs(float(r[name])) <= bound for t in (a,b) for r in t.values()):
                        raise ValueError(f'{table} {name} exceeds convergence tolerance at {clock}')
                    continue
                else:
                    atol,rtol = (1e-15,0.) if name=='time' else (1e-11,1e-6)
                difference = check(a,b,name,atol,rtol)
                key = (table,name)
                defects[key] = max(defects.get(key,0.), difference)
    for (table,name),error in sorted(defects.items()):
        print(f'{table},{name},{error:.12g}')
    if failures:
        raise SystemExit('\n'.join(failures))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='action',required=True)
    launch = sub.add_parser('run')
    launch.add_argument('aspect',type=Path)
    launch.add_argument('destination',type=Path)
    launch.add_argument('--solver',choices=['auto','direct','distributed Krylov','previous'],default='auto')
    launch.add_argument('--case',choices=CASES,default='seed')
    launch.add_argument('--nx',type=int,default=8)
    launch.add_argument('--steps',type=int,default=3)
    launch.add_argument('--ranks',type=int,default=2)
    launch.add_argument('--mpiexec',default='mpiexec')
    launch.add_argument('--plugin',type=Path)
    compare_parser = sub.add_parser('compare')
    compare_parser.add_argument('first',type=Path)
    compare_parser.add_argument('second',type=Path)
    compare_parser.add_argument('--from-step',type=int,help='First positive frame written after checkpoint resume.')
    args = parser.parse_args()
    if args.action == 'run':
        run(args)
    else:
        compare(args.first,args.second,restart_step=args.from_step)


if __name__ == '__main__':
    main()
