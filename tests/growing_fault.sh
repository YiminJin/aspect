#!/usr/bin/env python3
"""Check the three clocks, accepted history and the physical work gate without a donor."""
import argparse
import csv
from math import fsum, isclose
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument('filter_target', nargs='?', choices=['screen-output'], help=argparse.SUPPRESS)
parser.add_argument('--output', type=Path, default=Path('output-growing_fault'))
parser.add_argument('--transport-off-reference', action='store_true',
                    help='Check retained native-only output from e5c3326ca')
args = parser.parse_args()
output = args.output
for step in (1, 2, 3):
    with (output/f'balance-{step:04}.csv').open() as stream:
        balance, = csv.DictReader(stream)
    if (int(balance['step']) != step or not isclose(float(balance['time']), .005*step, abs_tol=1e-15)
        or not abs(float(balance['mechanical_residual'])) <= 1e-9
        or not abs(float(balance['phase_KKT'])) <= 1e-7 or not abs(float(balance['adjoint_error'])) < 1e-12):
        raise ValueError(f'Invalid accepted midpoint step {step}')
with (output/'sections-0003.csv').open() as stream:
    sections = list(csv.DictReader(stream))
if [int(row['section']) for row in sections] != list(range(9)) or any(row['formed'] != '1' for row in sections):
    raise ValueError('Incomplete material plane history')
slip = fsum(float(row['ds'])*float(row['slip']) for row in sections)
# Frozen native-only work and the new DG-history trajectory are distinct.
# The independent native area sum and the two-rank Krylov solve reproduce
# the transported reference at 15 ms (results/transport-all-faults).
reference = .000169302306477 if args.transport_off_reference else .00016936797630215438
if not args.transport_off_reference and 'transport_energy' not in balance:
    raise ValueError('Missing growing stress transport ledger')
files = list(output.glob('points-0003-r*.csv'))
if not files:
    raise ValueError('Missing native samples at 15 ms')
integrals = []
for path in files:
    with path.open() as stream:
        integrals.append(fsum(float(row['weight']) * float(row['signed_shear']) for row in csv.DictReader(stream)))
if not isclose(fsum(integrals), slip, rel_tol=1e-7, abs_tol=1e-11):
    raise ValueError('Native areal shear disagrees with section slip')
if not isclose(slip, reference, rel_tol=1e-7, abs_tol=1e-11):
    raise ValueError(f'Unexpected integrated slip {slip} m^2')
print('Nine material strips passed the coupled operator, returned-state and slip checks through 15 ms.')
