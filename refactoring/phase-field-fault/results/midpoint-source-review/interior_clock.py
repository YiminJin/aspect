"""Reproduce the prescribed interior velocity row through the ordinary Simulator."""
import argparse
import csv
import os
from pathlib import Path
import subprocess
import sys

bench = Path(__file__).resolve().parents[4] / 'benchmarks/growing_fault'
sys.path.insert(0, str(bench))
from parameter_file import function, subsection
sys.path.insert(0, str(bench/'timestep'))
from audit import ORDER


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ('aspect', 'checks_plugin', 'mesh_plugin', 'destination'):
        parser.add_argument(arg, type=lambda p: Path(p).resolve())
    parser.add_argument('--expect-old-endpoint', action='store_true',
                        help='Check that the historical executable reproduces its known endpoint substitution.')
    args = parser.parse_args()
    env = os.environ | dict.fromkeys(('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'DEAL_II_NUM_THREADS',
                                      'MKL_NUM_THREADS'), '1')
    args.destination.mkdir(parents=True, exist_ok=False)
    for moving in (False, True):
        directory = args.destination/('moving' if moving else 'fixed')
        directory.mkdir()
        inputs = (bench/'growing_seed.prm').read_text()
        inputs += f'\nset Additional shared libraries = {args.checks_plugin}, {args.mesh_plugin}\n'
        inputs += f'set Output directory = {directory}/output\n'
        inputs += subsection('Postprocess', 'set List of postprocessors = phase field fault history, midpoint mesh fields')
        inputs += subsection('Material model', subsection('Phase field fault', 'set Resistance law = linear dashpot'))
        horizontal_distance = 'if(t<.00375,abs(x-.75),abs(x-1.25))' if moving else 'abs(x-.75)'
        indicator = subsection('Indicator function', f'set Function expression = {horizontal_distance}+abs(y-.5)<1e-8;0')
        inputs += subsection('Prescribed solution', 'set List of model names = velocity function'
                             + subsection('Velocity function', indicator+function('(t/.005)/4096;0')))
        (directory/'input.prm').write_text(inputs)
        with (directory/'log').open('w') as stream:
            subprocess.run([args.aspect, 'input.prm'], cwd=directory, env=env, stdout=stream,
                           stderr=subprocess.STDOUT, check=True)
        observed = {}
        with (directory/'output/mesh-0001-r0.csv').open() as f:
            for row in csv.DictReader(f):
                if int(row['component']) != 0:
                    continue
                local = int(row['local'])
                index = ORDER[local]
                x0, y0, x1, y1 = (float(row[k]) for k in ('x0', 'y0', 'x1', 'y1'))
                x = x0 + (x1-x0)*(index%3)/2
                y = y0 + (y1-y0)*(index//3)/2
                if (x,y) in ((.75,.5), (1.25,.5)) and x not in observed:
                    value = observed[x] = float(row['value'])
                    print(directory.name, row['cell'], 'Q2 velocity-x local', local, (x,y),
                          f'{value:.17g} m/s, stage displacement {.0025*value:.17g} m')
        selected = 1.25 if moving and args.expect_old_endpoint else .75
        expected = (1. if args.expect_old_endpoint else .5)/4096
        if not abs(observed[selected]-expected) < 1.e-14:
            raise ValueError(f'{directory}: x={selected} should have velocity {expected:.17g} m/s')


if __name__ == '__main__':
    main()
