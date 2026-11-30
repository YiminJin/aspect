"""Reconstruct one cell's incoming cohesive transport energy from accepted output."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[4] / 'benchmarks/granite_fault_growth/amr'))
from trajectory import Case, values


def inspect(path):
    case = Case(path)
    prm = json.loads((path / 'parameters.json').read_text())
    mat = prm['Material model']['Phase field fault']
    phase = prm['Phase field']
    modulus = float(values(mat, 'Shear modulus'))
    viscosity = float(values(mat, 'Viscosity'))
    strength = float(values(mat, 'Cohesion'))
    toughness = float(values(phase, 'Fracture energy'))
    # AT1 normalizes the local coefficient by 8/3 on this fixture.
    magnitude = 2 * modulus * toughness / ((8/3) * case.ell * strength**2)
    initial = case.load(0)[0]
    first, _, sections1, book1 = case.load(1)
    second, _, sections2, book2 = case.load(2)
    dt = book2['time'][0] - book1['time'][0]
    relaxation = 1 / (1 + 0.5 * dt * modulus / viscosity)
    cell = first['cell'] == '58_1:3'
    assert cell.sum() == 72 and np.array_equal(first['cell'], second['cell'])
    assert np.array_equal(first['q'], second['q'])
    ids = first['section'][cell].astype(int)
    for strips in (sections1, sections2):
        assert np.all(strips['formed'][ids]) and np.all(strips['beta'][ids] == 0)
    initial_cell = '58_1:3' if '58_1:3' in initial['cell'] else '58_0:'
    initial_phase = initial['phi'][initial['cell'] == initial_cell]
    phi = first['phi'][cell]
    # At beta=0 the engineering component is 2*Axy. Eliminate stage shear
    # from the midpoint identity and its signed local slip-rate equation.
    delta = second['signed_shear'][cell] - first['signed_shear'][cell]
    incoming_shear = (2 * second['Axy'][cell] - relaxation * delta) / (2 * relaxation - 1)
    old_norm = sum(first[key][cell]**2 for key in ('Axx', 'Ayy', 'Azz')) + 2 * first['Axy'][cell]**2
    positive = phi > 0
    energy = modulus * (incoming_shear**2 / 2 - old_norm) * (1 - phi)**2
    weights = first['weight'][cell]
    contribution = sum(weights[positive] * energy[positive] / (magnitude * phi[positive] * (1 + phi[positive])))
    print(path, 'initial', initial_cell, 'phase min/max', initial_phase.min(), initial_phase.max(),
          'at 2.5 ms', phi.min(), phi.max(), 'positive points', positive.sum(),
          'inferred incoming shear min/max', incoming_shear.min(), incoming_shear.max(),
          'cell transport J/m', contribution, 'ledger J/m', book2['transport_energy'][0])
    return contribution, book2['transport_energy'][0]


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('missed', type=Path)
    parser.add_argument('uniform', type=Path)
    args = parser.parse_args()
    miss, miss_total = inspect(args.missed)
    clean, clean_total = inspect(args.uniform)
    defect = (miss - clean) - (miss_total - clean_total)
    print('difference of cell and ledger changes in J/m', defect)
