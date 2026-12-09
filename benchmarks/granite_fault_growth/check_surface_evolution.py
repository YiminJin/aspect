"""Run the ordinary oblique seed and verify its returned obstacle rows and crack work."""
import argparse
import csv
from pathlib import Path
import re
import subprocess
import sys
import time

import numpy as np
from check_fracture_rows import Cell, LAWS, surface_step

growing = Path(__file__).resolve().parents[1] / 'growing_fault'
sys.path.insert(0, str(growing))
from check_linear_backends import parameter_text
from parameter_file import subsection


def run(args):
    folder = args.directory.resolve()
    folder.mkdir(parents=True, exist_ok=False)
    plugins = [args.plugin.resolve()]
    if args.recorder:
        plugins.append(args.recorder.resolve())
    base = 'growing_seed_czm.prm' if args.law == 'CZM' else 'growing_seed.prm'
    params = [parameter_text(growing/base),
              f'set Additional shared libraries = {", ".join(map(str, plugins))}',
              f'set Output directory = {folder/"output"}',
              'set End time = 0.015', f'set Maximum first time step = {args.dt}', f'set Maximum time step = {args.dt}',
              subsection('Postprocess', 'set List of postprocessors = phase field fault history, returned phase rows'),
              subsection('Solver parameters', f'set Growing fault linear solver = {args.solver}'),
              subsection('Time stepping', 'set List of model names = convection time step, check returned midpoint')]
    # Stop at the twelfth physical correction interval. Adding 1.25 ms
    # twelve times can leave the clock one ULP short of the decimal end time.
    if args.dt == .00125:
        params.append(subsection('Termination criteria','set Termination criteria = end step\nset End step = 12'))
    prm = folder/'case.prm'
    prm.write_text('\n'.join(params)+'\n')
    command = [args.aspect.resolve(), prm]
    if args.ranks > 1:
        command = [args.mpiexec, '-np', str(args.ranks), *command]
    start = time.monotonic()
    with (folder/'run.log').open('w') as stream:
        subprocess.run(command, cwd=folder, stdout=stream, stderr=subprocess.STDOUT, check=True)
    print(f'{folder}: {time.monotonic()-start:.6g} wall seconds', flush=True)


def records(paths):
    rows = []
    for path in paths:
        with path.open() as stream:
            rows.extend(csv.DictReader(stream))
    return sorted(rows, key=lambda r: (r['cell'], int(r['local'])))


def check(args):
    folder = args.directory.resolve()
    out = folder/'output'
    intervals = round(.015/args.dt)
    kf = 26.6666666667 / (.25 * LAWS[args.law][2])
    log = (folder/'run.log').read_text()
    tangents = re.findall(r'Returned midpoint tangent relative error (\S+)', log)
    assert len(tangents)==1 and float(tangents[0])<2e-5, 'missing returned physical tangent check'
    clocks = re.findall(r'^\*\*\* Timestep (\d+):', log, re.M)
    assert list(map(int,clocks)) == list(range(intervals+1)), f'Incomplete trajectory or retry: {clocks}'
    assert len(list(out.glob('balance-*.csv')))==intervals
    assert len(list(out.glob('phase-rows-*.csv')))==intervals*args.ranks
    previous = None
    first = None
    summary = []
    released = 0
    for step in range(1, intervals+1):
        rows = records([out/f'phase-rows-{step:04}-r{r}.csv' for r in range(args.ranks)])
        assert len(rows) == 8*4*9
        cells = []
        for i in range(0,len(rows),9):
            cellrows = rows[i:i+9]
            row = cellrows[0]
            assert [(r['cell'], int(r['local'])) for r in cellrows] == [(row['cell'],j) for j in range(9)]
            box = np.array([row[k] for k in ('x0','y0','x1','y1')], float)
            cells.append(Cell(row['cell'], box[:2], box[2:], np.arange(i,i+9), 0))
        def col(k):
            return np.array([r[k] for r in rows],float)
        d0,stage,d1,mass,residual,status = map(col,('parent','stage','endpoint','mass_m2','residual_J_m','status'))
        assert np.isfinite([d0,stage,d1,mass,residual,status]).all()
        if previous is not None:
            np.testing.assert_array_equal(d0,previous)
        else:
            first = d0.copy()
        previous = d1.copy()
        np.testing.assert_allclose(stage,(d0+d1)*.5, atol=2e-15,rtol=0)
        assert np.min(d1-d0)>=-2e-14 and np.max(d1)<=1+2e-14
        pred = stage-residual/(kf*mass)
        hi = (1+d0)/2
        projected = stage-np.clip(pred,d0,hi)
        # Reconstruct the actual bound decision with tolerance for rounding
        # when undoing the row normalization in the recorder.
        reconstructed = np.where(pred<=d0,-1,np.where(pred>=hi,1,0))
        uncertain = np.minimum(abs(pred-d0),abs(pred-hi))<=1e-14
        assert (reconstructed[~uncertain]==status[~uncertain]).all()
        assert np.max(abs(projected))<=1e-7
        # Divide by Kf times the *positive* test mass to express the reaction
        # in the same units as the projected phase test. Coincident bounds
        # impose equality and permit either sign.
        g = residual/(kf*mass)
        lower_only = (status == -1) & (hi > d0)
        upper_only = (status == 1) & (hi > d0)
        assert np.all(g[lower_only]>=-1e-7) and np.all(g[upper_only]<=1e-7)
        assert np.all(abs(g[status==0])<=1e-7)
        assert (np.all(abs(stage[lower_only]-d0[lower_only])<=1e-7)
                and np.all(abs(stage[upper_only]-hi[upper_only])<=1e-7))
        released += np.count_nonzero((status==0) & (d1-d0>1e-7))
        with (out/f'balance-{step:04}.csv').open() as stream:
            ledger = {k:float(v) for k,v in next(csv.DictReader(stream)).items()}
        np.testing.assert_allclose(ledger['time'],args.dt*step,atol=5e-16,rtol=0)
        np.testing.assert_allclose(ledger['phase_KKT'],max(abs(projected)),atol=1e-11,rtol=0)
        assert ledger['mechanical_residual']<=1e-9
        e0,e1,surface = surface_step(cells,d0,d1,args.law,.25,10.,kf)
        work = float(kf*((d1-d0)@surface))
        np.testing.assert_allclose([ledger['fracture'],e1-e0,ledger['phase_work']],
                                   [e1,work,(d1-d0)@residual],rtol=1e-11,atol=2e-11)
        summary.append((step, ledger['time'], np.max(d1-first), np.count_nonzero(status==0),
                        e1,work,ledger['phase_KKT'],ledger['iterations']))
    if not (max(x[2] for x in summary)>1e-6 and released > 0):
        raise ValueError('The fixture did not release an irreversible phase coefficient')
    with (folder/'surface-evolution.csv').open('w') as stream:
        writer = csv.writer(stream)
        writer.writerow(('step','time_s','max_phase_change','free_rows','fracture_J_m','surface_work_J_m','KKT','corrections'))
        writer.writerows(summary)
    solves = log.count('prescribed solves 1,')
    print(f'{args.law}, {args.solver}, {args.ranks} ranks, dt={args.dt}: final {summary[-1]}, '
          f'{solves} prescribed solves, {len(clocks)-1-intervals} retries, tangent {tangents[0]}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('aspect',type=Path)
    parser.add_argument('plugin',type=Path,help='matching growing fault checks DSO')
    parser.add_argument('directory',type=Path)
    parser.add_argument('--recorder',type=Path,help='separate matching returned-phase-rows DSO for a historical SDK')
    parser.add_argument('--law',choices=('AT1','CZM'),default='CZM')
    parser.add_argument('--solver',choices=('direct','distributed Krylov'),default='direct')
    parser.add_argument('--ranks',type=int,choices=(1,2),default=1)
    parser.add_argument('--dt',type=float,choices=(.005,.0025,.00125),default=.005)
    parser.add_argument('--mpiexec',default='mpiexec')
    parser.add_argument('--check-only',action='store_true')
    args = parser.parse_args()
    if not args.check_only:
        run(args)
    check(args)
