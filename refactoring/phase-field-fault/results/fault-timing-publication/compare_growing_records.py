"""Compare two rank-matched growing/formed replays, including rejected attempts and traced solves."""
import argparse
import csv
import math
from itertools import zip_longest
from pathlib import Path


def compare_lines(label, first, second):
    for n, (reference, actual) in enumerate(zip_longest(first, second), 1):
        if reference != actual:
            raise ValueError(f"{label}, first different record {n}\ncommit 2: {reference}\nobserved: {actual}")


def compare_file(first, second):
    if first.read_bytes() != second.read_bytes():
        compare_lines(second, first.read_text().splitlines(), second.read_text().splitlines())
        raise ValueError(f'{second}: byte representation differs')


def physical_records(folder):
    prefixes = ('accepted-', 'balance-', 'fault-labels-', 'fields-', 'friction-pressure-',
                'incoming-', 'points-', 'sections-', 'work-')
    return {p.relative_to(folder) for p in folder.rglob('*')
            if p.name.startswith(prefixes) and p.suffix in ('.csv', '.txt')}


def check_initial_stress(directory):
    # The one-correction fixture initializes its 8 x 4 Cartesian mesh with
    # tau_xy = 100*x*y Pa. Each Q2 point value is exactly representable.
    output = directory/'limit/one-needed/output'
    lower_left = {}
    with (output/'points-0000-r0.csv').open() as stream:
        for row in csv.DictReader(stream):
            lower_left[row['cell']] = tuple(math.floor(4*float(row[k]))/4 for k in ('x','y'))
    seen = set()
    with (output/'fields-0000-r0.csv').open() as stream:
        for row in csv.DictReader(stream):
            component, local = int(row['component']), int(row['local'])
            if component not in (4, 5, 6):
                continue
            x, y = lower_left[row['cell']]
            xy = 100*(x+(local%3)/8)*(y+(local//3)/8)
            target = xy if component == 6 else 0.
            if float(row['value']) != target:
                raise ValueError(f"Initial cell {row['cell']}, component {component}, local {local}: "
                                 f"expected {target} Pa, got {row['value']} Pa")
            seen.add((row['cell'],component,local))
    if len(seen) != 864:
        raise ValueError('Incomplete initial DG stress frame')
    with (output/'sections-0000.csv').open() as stream:
        strips = list(csv.DictReader(stream))
        if len(strips)!=8 or any(float(s['age'])!=10. or float(s['slip'])!=0. for s in strips):
            raise ValueError('Growing initialization advanced slip or friction age')
    print('Initial nonuniform shear, zero normal stresses: all 864 DG coefficients exact; eight ages and slips exact')


def trace_events(log):
    names = ('*** Timestep', 'Stage assembly mode', 'Midpoint iteration', 'Growing Newton work:',
             'UMFPACK factorizations', 'Growing RSF work:')
    # Setup/solve wallclock seconds follow the independently reported true residual.
    return [line.partition(', setup ')[0] for line in log.read_text().splitlines() if any(n in line for n in names)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ('commit2', 'candidate'):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    baseline, candidate = args.commit2/'growing', args.candidate/'growing'
    for result in (baseline,candidate):
        check_initial_stress(result)
    for case in ('limit', 'oracle', 'constraints', 'lifecycle', 'friction', 'seed-direct-1',
                 'seed-direct-2', 'seed-distributed-1', 'seed-distributed-2', 'uniform-1',
                 'growing_fault_phase_prediction', 'growing_fault_startup_retry'):
        a, b = (root/case for root in (baseline, candidate))
        reference, measured = physical_records(a), physical_records(b)
        if reference != measured:
            raise ValueError(f'{case} differing file inventory {sorted(reference ^ measured)}')
        if not reference and case != 'growing_fault_startup_retry':
            raise ValueError(f'No physical records in {a}')
        for path in sorted(reference):
            compare_file(a/path, b/path)
        print(f'{case}: {len(reference)} byte-identical native, DG, section and work records')
    for name in ('limit.log', 'oracle.log', 'constraints.log', 'lifecycle.log', 'friction.log', 'formed.csv',
                 'work-direct-1.log', 'work-direct-2.log', 'work-distributed-1.log', 'work-distributed-2.log'):
        compare_file(baseline/name, candidate/name)
    print('Fixed rows, bounds, stage constraints, final residuals, rates, work, cutbacks and restarts matched')
    compare_file(args.commit2/'projection-check.log', args.candidate/'projection-check.log')
    for case in ('seed-trace', 'limit-trace'):
        a, b = [trace_events(d/case/'trace.log') for d in (args.commit2, args.candidate)]
        if not a:
            raise ValueError(f'Empty baseline assembly trace in {case}')
        compare_lines(case, a, b)
        print(f'{case}: {len(a)} identical ordered solver and assembly events')


if __name__ == '__main__':
    main()
