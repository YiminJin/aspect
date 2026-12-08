"""Check the last allowed growing Newton update through the ordinary Simulator."""
import argparse
import csv
import math
import os
from pathlib import Path
import re
import subprocess

from compare import continuation
from parameter_file import function, subsection


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('aspect', type=Path)
    parser.add_argument('destination', type=Path)
    args = parser.parse_args()
    executable = args.aspect.resolve()
    base = Path(__file__).with_name('growing_seed.prm').read_text()
    root = args.destination.resolve()
    root.mkdir(parents=True, exist_ok=False)
    env = os.environ | dict.fromkeys(('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'DEAL_II_NUM_THREADS',
                                      'MKL_NUM_THREADS'), '1')

    def run(name, phase, limit, *, accept=True, cut=False, dt=.005, oblique=False, tolerance=1.e-9, unloaded=False):
        directory = root / name
        directory.mkdir()
        output = directory / 'output'
        # A seed spanning the box fixes the prospective planes. A varying
        # parent shear stress (Pa) gives a nonzero momentum defect, even
        # after continuity restoration. Phase controls the coupled response.
        extra = '' if oblique else subsection('Material model', subsection('Phase field fault',
                                              'set Forward seed tip = 2,.5\nset Seed tangent angle = 0'))
        parent_shear = '0' if unloaded else '100*x*y'
        extra += subsection('Initial composition model', function(f'0;0;{parent_shear};{phase}'))
        if unloaded:
            # The friction law retains its independently prescribed 200 Pa adiabat.
            extra += '\nset Surface pressure = 0\n'
            extra += subsection('Boundary velocity model', function('0;0'))
        extra += subsection('Solver parameters', 'set Growing fault linear solver = direct')
        extra += subsection('Termination criteria', 'set Termination criteria = end step\nset End step = 1')
        extra += f'\nset Max nonlinear iterations = {limit}\nset Maximum first time step = {dt}\n'
        extra += f'set Nonlinear solver tolerance = {tolerance}\n'
        strategy = 'cut timestep size' if cut else 'abort program'
        extra += f'set Nonlinear solver failure strategy = {strategy}\nset Output directory = {output}\n'
        (directory / 'case.prm').write_text(base + extra)
        log = directory / 'log'
        with log.open('w') as stream:
            code = subprocess.run([executable, 'case.prm'], cwd=directory, env=env, stdout=stream,
                                  stderr=subprocess.STDOUT, timeout=60).returncode
        text = log.read_text()
        if (code == 0) != accept:
            raise RuntimeError(f'{name}: unexpected exit code {code}, see {log}')
        stages = [(int(i), float(m), float(p)) for i, m, p in
                  re.findall(r'Midpoint iteration (\d+), mechanics (\S+), projected phase (\S+)', text)]
        if not stages or not all(math.isfinite(m) and math.isfinite(p) for _, m, p in stages):
            raise ValueError(f'{name}: missing or nonfinite physical residuals')
        balances = sorted(output.glob('balance-*.csv'))
        if not accept:
            if balances or list(output.glob('*-0001*.csv')) or 'Aborting simulation as requested.' not in text:
                raise ValueError(f'{name}: expected ASPECT failure before publication')
            print(name, 'rejected', stages[-1], 'no published stage', flush=True)
            return stages, None, output
        if len(balances) != 1:
            raise ValueError(f'{name}: expected one published physical step')
        with balances[0].open() as f:
            balance, = csv.DictReader(f)
        mechanical, phase_kkt = float(balance['mechanical_residual']), float(balance['phase_KKT'])
        if not (abs(mechanical) <= tolerance and abs(phase_kkt) <= 1.e-7):
            raise ValueError(f'{name}: final plane residuals outside tolerance: {mechanical}, {phase_kkt}')
        if not (math.isclose(mechanical, stages[-1][1], rel_tol=1.e-5) and
                math.isclose(phase_kkt, stages[-1][2], rel_tol=1.e-5)):
            raise ValueError(f'{name}: ledger differs from residuals on the last checked plane map')
        if int(balance['iterations']) != stages[-1][0] or stages[-1][0] > limit:
            raise ValueError(f'{name}: published iteration inconsistent with final check')
        with (output / 'sections-0001.csv').open() as f:
            sections = list(csv.DictReader(f))
        rotated = [int(row['section']) for row in sections if abs(float(row['beta'])) > 1.e-8]
        if (len(sections) != (9 if oblique else 8) or any(row['formed'] != '1' for row in sections)
                or rotated != ([7, 8] if oblique else [])):
            raise ValueError(f'{name}: unexpected formed sections or selected planes, rotated {rotated}')
        print(name, 'accepted', balance['time'], stages[-1][0], 'correction(s), final physical residuals',
              mechanical, phase_kkt, flush=True)
        return stages, balance, output

    small, _, _ = run('one-needed', 1.e-7, 1)
    rejected, _, _ = run('two-needed-limit-one', 1.e-4, 1, accept=False)
    allowed, _, _ = run('two-needed-limit-two', 1.e-4, 2)
    if ([row[0] for row in small] != [0, 1] or [row[0] for row in allowed] != [0, 1, 2] or
            allowed[:2] != rejected or small[0][1] <= 1.e-9 or rejected[-1][1] <= 1.e-9):
        raise ValueError('The first physical update must resolve only the smaller phase case')

    retried, balance, retry_output = run('two-needed-cutback', 1.e-4, 1, cut=True)
    dt = float(balance['time'])
    cuts = (retry_output.parent / 'log').read_text().count('Trying to cut the current time step')
    if retried[:2] != rejected or not 0. < dt < .005 or cuts < 1:
        raise ValueError('Expected the same unsatisfied initial attempt and a shorter accepted interval')
    print('ASPECT cut back the unsatisfied first interval', cuts, 'time(s)', flush=True)
    _, _, clean = run('clean-smaller-interval', 1.e-4, 1, dt=dt)
    continuation(clean, retry_output, [1])

    # The oblique input leaves two unformed sections ahead of the seed tip.
    # After the sole correction the plane map changes. The very same fields
    # satisfy the loose tolerance on both maps and the tight one only on the first.
    planes, _, _ = run('plane-recheck-at-limit', 1.e-7, 1, oblique=True)
    tight, _, _ = run('plane-recheck-rejected', 1.e-7, 1, oblique=True, tolerance=1.e-10, accept=False)
    if ([row[0] for row in planes] != [0, 1, 1] or tight != planes or
            not (planes[1][1] < 1.e-10 < planes[2][1] <= 1.e-9)):
        raise ValueError('The terminal check must distinguish the old and final plane maps at fixed fields')
    print('Terminal recheck changed sections 7 and 8, physical mechanics', planes[1][1], 'to', planes[2][1])

    exact, _, output = run('unloaded-zero-tolerance', 1.e-4, 1, tolerance=0., unloaded=True)
    if (exact != [(0, 0., 0.)] or
            'Growing Newton work: directions=0 prescribed_solves=0' not in (output.parent / 'log').read_text()):
        raise ValueError('An exact physical equilibrium at zero tolerance should require no Newton corrections')


if __name__ == '__main__':
    main()
