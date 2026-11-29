"""Check prescribed DoFs on the SSPRK3 fields that carry the mature stress tensor."""

import argparse
import os
from pathlib import Path
import subprocess


def subsection(name, body):
    return f'subsection {name}\n{body}\nend'


def prescription(plugin, indicator, value=None):
    functions = subsection('Indicator function', f'set Function expression = {indicator}')
    if value is not None:
        functions += '\n' + subsection('Function', f'set Function expression = {value}')
    return subsection('Prescribed solution',
                      f'set List of model names = {plugin}\n' + subsection(plugin.capitalize(), functions))


def check_accepted_frames(output, expected_clocks, check_temperature):
    labels = sorted(output.glob('fault-labels-*.txt'))
    if len(labels) != len(expected_clocks):
        raise ValueError(f'{output}: {len(labels)} accepted frames, expected {len(expected_clocks)}')
    if not labels:
        return

    lines = (output / 'statistics').read_text().splitlines()
    values = [line.split() for line in lines if line and not line.startswith('#')]
    clocks = [float(row[1]) for row in values]
    if clocks != expected_clocks:
        raise ValueError(f'{output}: accepted clocks {clocks}, expected {expected_clocks}')
    if check_temperature:
        header = next(line for line in lines if line.endswith(': Maximal temperature (K)'))
        column = int(header.split(':', 1)[0].removeprefix('# ')) - 1
        if not abs(float(values[-1][column]) - 301.) < 1e-8:
            raise ValueError(f'{output}: temperature did not reach the prescribed 301 K')


def run(args, name, settings, expected_clocks, diagnostic=None):
    folder = args.destination / name
    folder.mkdir()
    base = args.install / 'benchmarks/fixed_fault/fixed_fault.prm'
    parameters = [f'include {base}', 'set Output directory = output', 'set End time = 0.0125',
                  subsection('Mesh refinement', 'set Initial global refinement = 3'),
                  subsection('Postprocess',
                             'set List of postprocessors = mature fault statistics, temperature statistics'),
                  settings]
    (folder / 'case.prm').write_text('\n'.join(parameters) + '\n')
    cmd = [str(args.install / 'bin/aspect-release'), 'case.prm']
    if args.ranks > 1:
        cmd = [args.mpiexec, '-n', str(args.ranks), *cmd]
    env = dict(os.environ, ASPECT_SOURCE_DIR=str(args.install), OMP_NUM_THREADS='1',
               DEAL_II_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1')
    log = folder / 'run.log'
    with log.open('w') as output:
        result = subprocess.run(cmd, cwd=folder, env=env, stdout=output,
                                stderr=subprocess.STDOUT, timeout=120)
    if diagnostic:
        if result.returncode == 0 or diagnostic not in ' '.join(log.read_text().split()):
            raise ValueError(f'{log}: expected rejection with {diagnostic}')
    else:
        result.check_returncode()
    check_accepted_frames(folder / 'output', expected_clocks, check_temperature=not diagnostic)
    print(f'{name}, {args.ranks} rank(s): {diagnostic or "prescribed temperature 301 K"}, '
          f'accepted clocks {expected_clocks}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('install', type=lambda path: Path(path).resolve())
    parser.add_argument('destination', type=Path)
    parser.add_argument('--ranks', type=int, choices=[1, 2], default=1)
    parser.add_argument('--mpiexec', default='mpiexec')
    args = parser.parse_args()
    args.destination.mkdir(parents=True, exist_ok=False)

    # Only bottom-left corner nodes are prescribed on the 8 by 8 grid.
    corner = 'if(x<0.01 & y<0.01,1,0)'
    error = 'Mature stress transport cannot advance prescribed DoFs on field stress_xx'
    run(args, 'initial-constraint', prescription('initial composition', corner), [], error)
    run(args, 'late-constraint', 'set Nonlinear solver scheme = single Advection, iterated Newton Stokes\n'
        + prescription('initial composition', f'if(t>0,{corner},0)'), [0.], error)
    run(args, 'temperature-only', subsection('Temperature field', 'set Temperature method = field') + '\n'
        + prescription('temperature function', 'if(x<.51,1,0)', '301'), [0., .0125])
