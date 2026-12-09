"""Compare complete physical publications and attempt histories on the archived fixtures."""
import argparse
import math
from pathlib import Path
import re
import sys

repo = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(repo / 'benchmarks/fixed_fault'))
from check_transport import read_spatial
sys.path.insert(0, str(repo / 'benchmarks/explicit_dg_transport'))
from check import read_output


# Attempt identity is (step, endpoint, duration). A repeated step can have a
# different endpoint. A continuation starts with step 2 and emits no initial frame.
INITIAL = (0, 0., 0.)
FIRST = (1, .0125, .0125)
SECOND = (2, .025, .0125)
DISCARD = (1, .025, .025)
CLEAN = [INITIAL, FIRST, SECOND]
RETRY = [INITIAL, DISCARD, FIRST, SECOND]
HEADER = re.compile(r'^\*\*\* Timestep (\d+):\s+t=([\d.eE+-]+) seconds, dt=([\d.eE+-]+) seconds$', re.M)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def check_log(log, expected, batches=None, rejection=None):
    content = log.read_text()
    matches = list(HEADER.finditer(content))
    actual = [(int(m[1]), float(m[2]), float(m[3])) for m in matches]
    require(actual == expected, f'{log}: expected attempts {expected}, found {actual}')
    if rejection:
        require(rejection in ' '.join(content.split()), f'{log}: missing rejection {rejection}')
    else:
        require('Termination requested by criterion:' in content, f'{log}: missing termination')
    for i, match in enumerate(matches):
        attempt = content[match.end():matches[i+1].start() if i+1 < len(matches) else len(content)]
        solve, published, _ = attempt.partition('   Postprocessing:')
        if expected[i] == DISCARD:
            require('Repeating the current time step' in solve and not published, f'{log}: missing retry decision')
        elif not (rejection and i == len(matches)-1):
            require(published, f'{log}: missing postprocessing at {expected[i]}')
        if batches is not None:
            counts = list(map(int, re.findall(r'DG physical stress transport: (\d+) SSPRK3 substeps', solve)))
            require(counts == batches[i], f'{log}: attempt {expected[i]} expected batches {batches[i]}, got {counts}')


def compare_files(left, right, patterns, expected):
    for root in (left, right):
        found = {f.name for pattern in patterns for f in root.glob(pattern)}
        require(found == expected, f'{root}: missing {sorted(expected-found)}, extra {sorted(found-expected)}')
    for name in sorted(expected):
        data = (left/name).read_bytes()
        require(data.strip() and data == (right/name).read_bytes(), f'{left/name}: empty or different records')
    return len(expected)


def accepted_stress(out, ranks, steps):
    spatial = read_spatial(out, ranks)
    nodes = {(cell, c, node) for _, _, cell, node, c in spatial}
    require(nodes == {(cell, c, node) for cell in ('0_0:', '1_0:') for c in range(3) for node in range(9)},
            f'{out}: incomplete spatial component identities')
    for step in range(steps):
        keys = []
        for rank in range(ranks):
            lines = (out/f'accepted-{step}-{rank}').read_text().splitlines()
            require(tuple(map(float, lines[0].split())) == CLEAN[step][1:], f'{out}: wrong stress clock')
            for line in lines[3:]:
                cell, component, node, value = line.split()
                require(math.isfinite(float(value)), f'{out}: nonfinite accepted stress')
                keys.append((cell, int(component), int(node)))
        require(len(keys) == len(nodes) and set(keys) == nodes, f'{out}: incomplete accepted stress keys at {step}')


def mature(a, b):
    patterns = ('accepted-*', 'spatial-*', 'published-*', 'spin-values', 'load-*', 'endpoint-error')
    cases = ['clean', 'mpi', 'retry', 'newton']
    cases += [f'{case}-{n}' for case in ('spin-order', 'nonfinite-inflow', 'stage-overflow') for n in (1, 2)]
    count = 0
    for case in cases:
        ranks = 2 if case == 'mpi' or case.endswith('-2') else 1
        spin = case.startswith('spin-order')
        failed = case.startswith(('nonfinite-inflow', 'stage-overflow'))
        attempts = RETRY if case == 'retry' else CLEAN[:2] if spin or failed else CLEAN
        steps = 1 if failed else 3
        batches = [[] if x == INITIAL or (failed and x == FIRST) else [5 if x == DISCARD else 3] for x in attempts]
        rejection = None
        if failed:
            rejection = ('Nonfinite exterior parent stress yy' if case.startswith('nonfinite') else 'Nonfinite owned DG stage coefficient yy')
        files = {'spin-values'} if spin else (
            {f'{kind}-{r}' for r in range(ranks) for kind in ('spatial', 'published')} |
            {f'accepted-{s}-{r}' for r in range(ranks) for s in range(steps)})
        if not spin and not failed:
            files.update(('load-0.012500', 'endpoint-error'))
        if case == 'retry':
            files.add('load-0.025000')
        left, right = (root/'mature-transport'/case for root in (a,b))
        count += compare_files(left/'output', right/'output', patterns, files)
        for side in (left, right):
            check_log(side/'run.log', attempts, batches, rejection)
            if not spin:
                accepted_stress(side/'output', ranks, steps)
    return count


def scalar(a, b):
    good = 'both-listed box-inflow broadcast default generic-stress-name implicit-reaction mixed mixed-mpi static-inflow stationary-ordinary-boundary swapped'.split()
    failures = {'explicit-reaction': 'cannot omit a reaction increment for tracer',
                'unsupported-inflow': "stage-time support in boundary composition model 'initial composition'",
                'unlisted-inflow': 'Missing prescribed boundary composition for tracer',
                'method-count': 'length of the list of names for the field method',
                'wrong-field-type': 'Midpoint fault phase requires a 2-D DGQ2 phase field',
                'removed-selector': 'No entry with name <SSPRK3 fields> was declared'}
    count = 0
    for case in [*good, *failures]:
        ranks = 2 if case in ('mixed-mpi','unsupported-inflow','unlisted-inflow') else 1
        attempts = CLEAN if case in good else CLEAN[:2] if case in ('explicit-reaction','unsupported-inflow','unlisted-inflow') else []
        steps = len(attempts) if case in good else max(0,len(attempts)-1)
        files = {f'coefficients-{s}-{r}' for s in range(steps) for r in range(ranks)}
        if steps:
            files.update(f'publication-{r}' for r in range(ranks))
        left, right = (root/'scalar'/case for root in (a,b))
        count += compare_files(left/'output', right/'output', ('coefficients-*','publication-*'), files)
        for side in (left, right):
            check_log(side/'run.log', attempts, rejection=failures.get(case))
            if steps:
                data = read_output(side/'output', ranks)
                fields = {'companion','stress_xy' if case == 'generic-stress-name' else 'tracer'}
                for step,(clock,values) in data.items():
                    require(clock == CLEAN[step][1:] and set(values) == {(cell,f) for cell in ('0_0:', '1_0:') for f in fields},
                            f'{side}: incomplete scalar fields at {step}')
    return count


def constraints(a,b):
    count = 0
    for ranks in (1,2):
        for case, attempts, frames in [('initial-constraint', [INITIAL], 0), ('late-constraint', CLEAN[:2], 1),
                                       ('temperature-only', CLEAN[:2], 2)]:
            left, right = (root/f'constraint-probe-{ranks}'/case for root in (a,b))
            count += compare_files(left/'output', right/'output', ('fault-labels-*',),
                                   {f'fault-labels-{s:05}.txt' for s in range(frames)})
            for side in (left,right):
                check_log(side/'run.log', attempts, rejection=None if frames==2 else 'cannot advance prescribed DoFs on field stress_xx')
    return count


def checkpoints(a,b):
    for previous, current, attempts in [('picard','picard',CLEAN), ('newton','newton',CLEAN), ('retry','retry',RETRY),
                                        ('same-version','same-version',[SECOND]), ('same-version','cross-version',[SECOND])]:
        left = a/'mature-checkpoint'/previous
        right = b/'mature-checkpoint'/current
        steps = [2] if attempts == [SECOND] else range(3)
        files = {'publication-0'}
        for s in steps:
            files.update((f'coefficients-{s}-0', f'fault-labels-{s:05}.txt', f'material-{s}-rank0.csv',
                          f'material-{s}-surface-0.csv', f'tractions-{s}.csv'))
        compare_files(left/'output', right/'output',
                      ('coefficients-*','fault-labels-*','material-*.csv','tractions-*.csv','publication-*'), files)
        for side in (left,right):
            check_log(side/'log', attempts, [[] if t==INITIAL else [1] for t in attempts])
            cells = {f'0_2:{i}{j}' for i in range(4) for j in range(4)}
            for step in steps:
                path = side/'output'/f'coefficients-{step}-0'
                clock, *rows = path.read_text().splitlines()
                require(tuple(map(float, clock.split())) == CLEAN[step][1:], f'{path}: wrong clock')
                keys = []
                for row in rows:
                    cell, field, fe, *numbers = row.split()
                    require(len(numbers) == 13 and all(map(math.isfinite, map(float,numbers))), f'{path}: bad DGQ2 row')
                    keys.append((cell, field))
                fields = ('stress_xx', 'stress_yy', 'stress_xy', 'phase_field')
                require(len(keys) == 64 and set(keys) == {(c,f) for c in cells for f in fields},
                        f'{path}: incomplete DGQ2 component records')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for side in ('before','after'):
        parser.add_argument(side, type=Path)
    args = parser.parse_args()
    for check in (mature, constraints, scalar):
        print(f'{check.__name__}: {check(args.before,args.after)} complete matching publications')
    checkpoints(args.before,args.after)
    print('Five mature checkpoint comparisons passed')


if __name__ == '__main__':
    main()
