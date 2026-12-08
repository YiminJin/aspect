"""Compare full-precision physical exports and Newton trial histories on the same rank layout."""
import argparse
from itertools import zip_longest
from pathlib import Path
import re


GROUPS = ('mature-work', 'patch', 'prescribed', 'interior', 'pulse', 'zero-duration', 'same-duration')
PHYSICAL = ('*.csv', 'fault-labels-*.txt', 'fault-[0-9]*.txt', 'stokes_residuals.txt', 'fault-checks')
EVENT = re.compile(r'^\s*(Coupled fault Newton \d+:.*|Mature probe mechanics completion:.*|'
                   r'Relative nonlinear residual \(Stokes system\).*|Repeating the current time step.*|'
                   r'\*\*\* Timestep \d+:.*|Postprocessing:)$')


def cases(root, group):
    path = root / group
    return [path] if (path/'output').is_dir() else sorted(case for case in path.iterdir() if (case/'output').is_dir())


def records(root):
    return {p.relative_to(root) for group in GROUPS for pattern in PHYSICAL
            for case in cases(root,group) for p in (case/'output').glob(pattern)}


def compare(baseline, candidate):
    previous, current = records(baseline), records(candidate)
    if previous != current:
        raise ValueError(f'Physical exports differ: {sorted(previous ^ current)}')
    for group in GROUPS:
        batch = sorted(p for p in previous if p.parts[0] == group)
        if not batch:
            raise ValueError(f'Missing {group} exports')
        for path in batch:
            left, right = baseline/path, candidate/path
            if left.read_bytes() != right.read_bytes():
                for n, (a, b) in enumerate(zip_longest(left.read_text().splitlines(), right.read_text().splitlines()), 1):
                    if a != b:
                        raise ValueError(f'{path}, first differing row {n}: {a!r} / {b!r}')
                raise ValueError(f'{path}: byte representation differs')
        log_paths = [(case/'log').relative_to(baseline) for case in cases(baseline,group)]
        events = 0
        for path in log_paths:
            def read(root):
                return [m[1] for line in (root/path).read_text().splitlines() if (m := EVENT.match(line))]
            a, b = read(baseline), read(candidate)
            if a != b:
                raise ValueError(f'{path}: first different solver event {next((pair for pair in zip_longest(a,b) if pair[0] != pair[1]), None)}')
            events += len(a)
        print(f'{group}: {len(batch)} byte-identical physical exports; {events} matching timestep and solver events')

    # deal.II's one fixed-size mesh attachment holds ASPECT's current and old
    # solution vectors. Compare the actual stored DG data of the interior and
    # boundary-spanning cases at every checkpoint they wrote, including zero.
    for name in ('interior/clean', 'prescribed/newton'):
        relative = Path(name)/'output/restart'
        saves = sorted(path.relative_to(baseline) for path in (baseline/relative).glob('*/mesh_fixed.data'))
        assert len(saves) == 3
        for path in saves:
            if (baseline/path).read_bytes() != (candidate/path).read_bytes():
                raise ValueError(f'Checkpointed field attachment differs in {path}')
        print(f'{name}: {len(saves)} byte-identical checkpointed FE field attachments')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('baseline', type=Path)
    parser.add_argument('candidate', type=Path)
    args = parser.parse_args()
    compare(args.baseline, args.candidate)
