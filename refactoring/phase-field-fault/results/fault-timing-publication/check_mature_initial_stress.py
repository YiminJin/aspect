"""Recover the zero-duration patch's Q2 DG coefficients from native Gauss samples."""
import argparse
import csv
from collections import defaultdict
from pathlib import Path
import sys

import numpy as np

root = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(root/'benchmarks/fixed_fault/curved_mature'))
from check_restart import run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('snapshot', 'results'):
        parser.add_argument(name, type=lambda value: Path(value).resolve())
    args = parser.parse_args()
    prefix = args.snapshot/'prefix'
    plugins = [args.snapshot/'plugins'/('lib'+name+'.release.so') for name in ('mature_midpoint_patch','layered_moving_fault')]
    settings = ('''set Nonlinear solver scheme = single Advection, iterated Newton Stokes
subsection Termination criteria
  set Termination criteria = end step
  set End step = 0
end
subsection Postprocess
  set List of postprocessors = moving fault samples, mature fault statistics
end
''')
    out = run('zero-duration', prefix/'benchmarks/fixed_fault/midpoint_patch/patch.prm', plugins,
              root=args.results, prefix=prefix, settings=settings)
    cells = defaultdict(list)
    with (out/'material-0-rank0.csv').open() as stream:
        for row in csv.DictReader(stream):
            cells[row['cell']].append(row)
    assert len(cells) == 28
    # Tensor-product Lagrange interpolation from Gauss(3) to DGQ2 nodes.
    gauss = np.polynomial.legendre.leggauss(3)[0]
    nodes = (-1.,0.,1.)
    interpolation = np.array([[np.prod([(node-other)/(g-other) for other in gauss if other != g])
                              for g in gauss] for node in nodes])
    worst = np.zeros(3)
    for cell, rows in cells.items():
        ordered = sorted(rows, key=lambda r: (round(float(r['y']),12),float(r['x'])))
        assert len(ordered) == 9 and len({r['q'] for r in ordered}) == 9
        initial = np.array([.3+.5*float(r['y']) for r in ordered])
        for component, name in enumerate(('tauxx','tauyy','tauxy')):
            observed = np.array([float(r[name]) for r in ordered])
            defect = observed - (initial if component < 2 else 0.)
            coefficients = interpolation @ defect.reshape(3,3) @ interpolation.T
            if not np.isfinite(coefficients).all() or np.max(abs(coefficients)) > 2.e-13:
                raise ValueError(f'{cell} {name} initial DG coefficient defect {coefficients}')
            worst[component] = max(worst[component],np.abs(coefficients).max())
    with (out/'material-0-surface-0.csv').open() as stream:
        labels = list(csv.DictReader(stream))
    assert len(labels) == 3 and all(float(row['slip']) == 0 for row in labels)
    rates = [float(row['V_m_s']) for row in labels]
    np.testing.assert_allclose(rates, 3./13., atol=2.e-12, rtol=0.)
    assert not (out/'material-1-rank0.csv').exists()
    print('756 initial DG coefficients; maximum xx, yy, xy defects (Pa)', *worst,
          'and maximum initialized rate (m/s)', max(rates))


if __name__ == '__main__':
    main()
