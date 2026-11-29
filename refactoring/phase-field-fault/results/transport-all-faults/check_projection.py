"""Measure the DGQ2 projection alone on a recorded cut-cell endpoint (no spatial advance)."""
import argparse
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np
from numpy.polynomial.legendre import legvander2d

STRESS = ['tauxx', 'tauyy', 'tauzz', 'tauxy']


def points(directory, step):
    cells = defaultdict(dict)
    for path in sorted(directory.glob(f'points-{step:04d}-r*.csv')):
        with path.open() as stream:
            for row in csv.DictReader(stream):
                cell, q = row['cell'], int(row['q'])
                if q in cells[cell]:
                    raise ValueError(f'Duplicate {cell}, {q}')
                cells[cell][q] = row
    if not cells:
        raise ValueError(f'No native samples in {directory} at step {step}')
    return cells


def project(rows):
    coords = np.array([[float(row[d]) for d in ('x', 'y')] for row in rows])
    x, y = (2*(coords-coords.min(axis=0))/np.ptp(coords, axis=0)-1).T
    # Any cellwise affine mapping spans the same Q2 space. Solve in a
    # Legendre basis by weighted least squares. The input area is mapped JxW
    # on the split native rule. For these order-six rules the mass is exact.
    basis = legvander2d(x, y, [2, 2])
    w = np.array([float(row['weight']) for row in rows])
    native = np.array([[float(row[d]) for d in STRESS] for row in rows])
    coefficients, _, rank, _ = np.linalg.lstsq(np.sqrt(w[:, None])*basis,
                                                np.sqrt(w[:, None])*(native-native[0]), rcond=None)
    if rank != 9 or not np.all(np.isfinite(native)) or w.min() <= 0:
        raise ValueError('Invalid cut-cell projection controls')
    return native, native[0]+basis@coefficients, basis, w


def run(args):
    source = points(args.source, args.step)
    candidate = points(args.candidate, args.step) if args.candidate else None
    energy_change, squared, area = 0., 0., 0.
    max_defect, max_moment, max_compare = -1., 0., 0.
    for cell, keyed in sorted(source.items()):
        keys = sorted(keyed)
        rows = [keyed[q] for q in keys]
        native, projected, basis, w = project(rows)
        delta = projected-native
        contraction = (delta*(projected+native))@[1., 1., 1., 2.]
        energy_change += w@contraction/(4*args.modulus)
        squared += w@(delta**2@[1.,1.,1.,2.])
        area += sum(w)
        max_moment = max(max_moment, np.max(np.abs(basis.T@(w[:,None]*delta))))
        if len({r['section'] for r in rows}) > 1 and np.max(abs(delta)) > max_defect:
            i, c = np.unravel_index(np.argmax(abs(delta)), delta.shape)
            max_defect = abs(delta[i,c])
            worst = (cell, keys[i], rows[i]['section'], STRESS[c], native[i,c], projected[i,c])
        if candidate:
            if keyed.keys() != candidate[cell].keys():
                raise ValueError(f'Different native quadrature IDs in {cell}')
            measured = np.array([[float(candidate[cell][q][d]) for d in STRESS] for q in keys])
            if not np.all(np.isfinite(measured)):
                raise ValueError(f'Nonfinite candidate at {cell}')
            max_compare = max(max_compare, np.max(np.abs(measured-projected)))
            np.testing.assert_allclose(measured,projected,atol=1.e-6,rtol=1.e-7,err_msg=f'{cell}')
    if candidate and set(source) != set(candidate):
        raise ValueError('Different cell identities')
    if max_defect <= 0:
        raise ValueError('No measurable native variation across a strip knot')
    print(f'{len(source)} cells, total area {area:.12g} m²')
    print(f'Largest cut-cell absolute component difference {max_defect:.12g} Pa at {worst}')
    print(f'RMS tensor difference {np.sqrt(squared/area):.12g} Pa')
    print(f'Maximum weighted moment error {max_moment:.12g} Pa m²')
    print(f'Elastic energy change due to projection {energy_change:.12g} J/m')
    if candidate:
        print(f'Maximum difference from independently projected endpoint {max_compare:.12g} Pa')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('--candidate', type=Path)
    parser.add_argument('--step', type=int, default=1)
    parser.add_argument('--modulus', type=float, default=1.e6, help='shear modulus (Pa)')
    run(parser.parse_args())
