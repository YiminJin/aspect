"""Check a position-only gravity plugin and a frozen reference column on the mature fault."""
import argparse
import math
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

root = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(root / 'benchmarks/fixed_fault/phase_ridge'))
from check_stage_pressure import read_rows, settings, subsection


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('aspect', 'ridge_plugin', 'gravity_plugin', 'destination'):
        parser.add_argument(name, type=lambda value: Path(value).resolve())
    args = parser.parse_args()
    env = os.environ | dict.fromkeys(('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'DEAL_II_NUM_THREADS'), '1')
    for case in ('static-surface', 'dynamic-surface', 'frozen'):
        work = args.destination/case
        work.mkdir(parents=True)
        source = settings('mature', 'quadratic' if case == 'dynamic-surface' else 'static', args.ridge_plugin, None)
        source += subsection('Material model', subsection('Simple model', 'set Reference density = .25'))
        source += f'\nset Additional shared libraries = {args.ridge_plugin}, {args.gravity_plugin}\nset Output directory = output\n'
        if case == 'frozen':
            source += ('\nset Surface pressure = 100\nset Adiabatic surface temperature = 293\n' + subsection('Gravity model', 'set Model name = function\n'+
                       subsection('Function', 'set Function expression = 0;-1-t')) +
                       subsection('Adiabatic conditions model', subsection('Compute profile',
                                  'set Use surface condition function = false')))
        else:
            source += subsection('Gravity model', 'set Model name = my gravity')
        (work/'case.prm').write_text(source)
        with (work/'log').open('w') as log:
            subprocess.run([args.aspect, 'case.prm'], cwd=work, env=env, stdout=log,
                           stderr=subprocess.STDOUT, timeout=90, check=True)

        # The release Euler column samples g at the preceding depth and uses
        # linear interpolation in between. MyGravity supplies g=(y,42) m/s²
        # on a 1 m square, so pressure decreases with depth. The frozen column
        # initially sees g=(0,-1) independent of later ordinary gravity values.
        depth = np.linspace(0., 1., 65)
        gradient = np.full(64, .25) if case == 'frozen' else -.25*np.hypot(1.-depth[:-1], 42.)
        hydrostatic = np.r_[0., np.cumsum(gradient / 64.)]
        def expected(z, time):
            surface = 100.+20.*time+400.*time*time if case == 'dynamic-surface' else 100.
            return surface + np.interp(z, depth, hydrostatic)

        peak = 0.
        for step, time in enumerate((0., .05)):
            rows = read_rows(work/'output'/f'trace-pressure-{step}-r0.csv')
            assert rows
            for row in rows:
                # Independently project the sampled point onto its physical segment.
                a, b = [np.array([float(row[k+'x']), float(row[k+'y'])]) for k in ('a','b')]
                direction = b-a
                q = np.array([float(row['x']), float(row['y'])])
                foot = a + np.clip((q-a)@direction / (direction@direction), 0., 1.)*direction
                error = abs(float(row['N'])-expected(1.-foot[1], time))
                if not error <= 8.e-12:
                    raise ValueError(f"{case} cell {row['cell']}, q={row['q']}: pressure error {error} Pa")
                peak = max(peak, error)
        ordinary = np.loadtxt(work/'output/depth_average.txt')
        for time,z,_,pressure in ordinary:
            if not math.isclose(pressure, expected(z,time), rel_tol=5.e-6):
                raise ValueError(f'{case} ordinary pressure {pressure} Pa at {time} s, {z} m')
        print(f'{case}: max native midpoint pressure error {peak:.4g} Pa', flush=True)


if __name__ == '__main__':
    main()
