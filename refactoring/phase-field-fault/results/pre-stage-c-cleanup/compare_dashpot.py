"""Compare two serial 45-degree finite-slip replays at the frozen Stage B tolerances."""
import argparse
import csv
from pathlib import Path
import sys

directory = Path(__file__).resolve().parent
pilot = directory.parents[3] / 'benchmarks/growing_fault/nodal_friction'
sys.path[:0] = [str(pilot), str(pilot.parent), str(directory.parent / 'material-unification')]
from check_finite_slip import compare_ranks, measure
from cross_build import check_growing_tables


def compare_case(parent, candidate, report, name, speed):
    expected = [] if speed == 0 else [
        'rigid stage maximum Pa', 'recovered maximum Pa', 'rigid knot slip term Pa m',
    ]
    metrics = []
    for build, root in [('parent', parent), ('candidate', candidate)]:
        results = report / build
        failures = measure(root / name, speed, results)
        if failures != expected:
            raise ValueError(f'{root / name}: expected {expected}, got {failures}')
        with (results / f'{name}-metrics.csv').open() as stream:
            metrics.append({row['quantity']: float(row['value']) for row in csv.DictReader(stream)})

    a, b = parent / name, candidate / name
    results = report / name
    results.mkdir(exist_ok=True)
    # Use the Stage B per-component budgets for native, returned and nodal fields.
    differences = compare_ranks(a, b, results)
    if differences:
        raise ValueError(f'{name}: {differences}')
    # Also use the ordinary same-mesh restart budget on the complete FE solution.
    for step in (0, 1):
        check_growing_tables(a / 'output', b / 'output', step, adiabatic=False)
    quantities = ['accepted work J/m', 'rigid knot momentum Pa m', 'rigid knot slip term Pa m']
    quantities.extend(f'node {node} rate m/s' for node in range(4))
    for key in quantities:
        if metrics[0][key] != metrics[1][key]:
            raise ValueError(f'{name}: {key} changed from {metrics[0][key]} to {metrics[1][key]}')
    print(f'{name}: identical signed rates, work and rigid knot-cell row; '
          f'{len(expected)} recorded accuracy failures.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for argument in ('parent', 'candidate', 'report'):
        parser.add_argument(argument, type=Path)
    args = parser.parse_args()
    for name, speed in [('static', 0.), ('moving', 6.)]:
        compare_case(args.parent, args.candidate, args.report, name, speed)
