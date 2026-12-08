"""Exercise collective trial, immutable-parent and condensed free-row failures through ASPECT's timestep policy."""
import argparse
import csv
import json
import math
import os
from pathlib import Path
import re
import subprocess

from compare import continuation
from parameter_file import subsection


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('aspect', 'plugin', 'destination'):
        parser.add_argument(name, type=lambda path: Path(path).resolve())
    parser.add_argument('--mpiexec', default='mpirun')
    parser.add_argument('--ranks', type=int, default=2)
    args = parser.parse_args()
    if args.ranks < 2:
        parser.error('at least two ranks are needed to distinguish an owner failure')
    args.destination.mkdir(parents=True, exist_ok=False)
    env = os.environ | dict.fromkeys(('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS',
                                      'MKL_NUM_THREADS', 'DEAL_II_NUM_THREADS'), '1')
    base = Path(__file__).with_name('growing_seed.prm').read_text()

    def run(name, solver, failure='', dt=.005, invalid_gravity=False):
        directory = args.destination / name
        directory.mkdir()
        output = directory / 'output'
        plugins = ('midpoint failure check, ' if failure else '') + 'growing fault samples'
        extra = subsection('Postprocess', 'set List of postprocessors = ' + plugins)
        if failure:
            extra += subsection('Postprocess', subsection('Midpoint failure check', 'set Failure = ' + failure))
        if invalid_gravity:
            extra += subsection('Gravity model', subsection('Vertical', 'set Magnitude = 1'))
        extra += subsection('Termination criteria', 'set Termination criteria = end step\nset End step = 1')
        extra += subsection('Solver parameters', f'set Growing fault linear solver = {solver}')
        extra += f'\nset Additional shared libraries = {args.plugin}\nset Maximum first time step = {dt}\n'
        extra += f'set Nonlinear solver failure strategy = cut timestep size\nset Output directory = {output}\n'
        (directory / 'case.prm').write_text(base + extra)
        log = directory / 'log'
        with log.open('w') as stream:
            rc = subprocess.run([args.mpiexec, '-np', str(args.ranks), args.aspect, 'case.prm'],
                                cwd=directory, env=env, stdout=stream, stderr=subprocess.STDOUT,
                                timeout=120).returncode
        text = log.read_text()
        if failure and text.count(f'Midpoint failure check {failure} on {args.ranks} ranks.') != 1:
            raise ValueError(f'{name} did not report the expected error on every rank. See {log}')
        cuts = text.count('Trying to cut the current time step')
        if failure == 'point parent' or invalid_gravity:
            reason = 'Invalid accepted phase' if failure else 'Growing fault mechanics requires zero gravity'
            if rc == 0 or reason not in text or cuts or list(output.glob('*-0001*.csv')):
                raise ValueError(f'{name} should abort with its original diagnostic before publication. See {log}')
            print(name, 'fatal on unchanged first interval;', reason)
            return None
        if rc or cuts != int(bool(failure)):
            raise ValueError(f'{name} exited {rc} with {cuts} cutbacks. See {log}')
        if failure == 'point trial' and f'Midpoint trial rejected on rank {args.ranks-1}, cell ' not in text:
            raise ValueError(f'{name} lost its material owner and cell. See {log}')
        if failure == 'direct residual':
            # The independently prescribed large value is included in the
            # bordered norm and excluded from the condensed free-load scale.
            first = text.partition('Midpoint failure check')[0]
            ratios = re.findall(r'maximum true relative residual (\S+) \(border force scaled by G\), '
                                r'final condensed free residual (\S+), residual polishes (\d+)', first)
            if not ratios:
                raise ValueError(f'{name} did not exercise the free residual error. See {log}')
            bordered, condensed, refinements = ratios[-1]
            details = re.findall(r'First condensed free row exceeding the norm budget: (\d+), '
                                 r'r \+ \(A - BC\)d = (\S+), budget (\S+)', first)
            box = json.loads((output / 'parameters.json').read_text())['Geometry model']['Box']
            nx, ny = (int(box[f'{axis} repetitions']['value']) for axis in ('X', 'Y'))
            # First DG row follows both Q2 displacement components and Q1 pressure.
            first_phase = 2 * (2*nx+1) * (2*ny+1) + (nx+1) * (ny+1)
            if not details or int(details[0][0]) != first_phase or abs(float(details[0][1])) <= float(details[0][2]):
                raise ValueError(f'{name}: expected the first failed physical equation at row {first_phase}. See {log}')
            # The first free row requires x+y=-0.13. Both components near
            # ±4.51e8 have identical binary spacing. Their sum cannot land
            # closer to -0.13 than the distance to the nearest lattice point.
            spacing = math.ulp((.13 + .29) * 2**30)
            lower_bound = abs(math.remainder(.13, spacing)) / math.hypot(.13, .29)
            if not (0 <= float(bordered) < 8.e-13 < lower_bound
                    and float(condensed) >= lower_bound * (1-1.e-5) and int(refinements) == 3):
                raise ValueError(f'{name} did not distinguish the two equations. See {log}')
            print(name, 'augmented ratio', bordered, 'condensed free ratio', condensed,
                  'analytic lower bound', lower_bound, 'refinements', refinements,
                  'first free row and defect', *details[0][:2])
        with (output / 'balance-0001.csv').open() as stream:
            balance, = csv.DictReader(stream)
        t = float(balance['time'])
        if not (math.isfinite(t) and t > 0 and (t < dt if failure else t == dt)):
            raise ValueError(f'{name} accepted an unexpected duration {t}. See {log}')
        print(name, 'accepted', t, 's after', cuts, 'cutbacks')
        return t, output

    for solver in ('direct', 'distributed Krylov'):
        label = solver.split()[0]
        clean = {}
        failures = ('point trial', 'direct residual') if solver == 'direct' else ('point trial',)
        for failure in failures:
            t, output = run(label + '-' + failure.replace(' ', '-'), solver, failure)
            if t not in clean:
                _, clean[t] = run(label + '-clean-' + str(t), solver, dt=t)
            continuation(clean[t], output, [1])
        run(label + '-invalid-parent', solver, 'point parent')
    run('invalid-gravity', 'direct', invalid_gravity=True)


if __name__ == '__main__':
    main()
