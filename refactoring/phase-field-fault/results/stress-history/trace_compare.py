"""Check the scoped mature and scalar transport outputs across the ownership move."""
import argparse
from pathlib import Path
import re


def records(root, patterns):
    return {f.relative_to(root): f.read_bytes() for pattern in patterns for f in root.glob(pattern)}


def batches(log):
    attempts = re.split(r'^\*\*\* Timestep (\d+):[^\n]*$',log.read_text(),flags=re.MULTILINE)
    counts = []
    for step, attempt in zip(attempts[1::2],attempts[2::2]):
        # The spatial verification postprocessor calls the DG operator on eight
        # manufactured fields. Count the material's calls during the solve.
        attempt = attempt.partition('   Postprocessing:')[0]
        substeps = re.findall(r'DG physical stress transport: (\d+) SSPRK3 substeps',attempt)
        if int(step) == 0:
            assert not substeps
        else:
            assert len(substeps) == 1
        counts.append(int(substeps[0]) if substeps else 0)
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for side in ('before','after'):
        parser.add_argument(side,type=Path)
    args = parser.parse_args()
    for name, patterns in [
        ('mature-transport', ['*/output/'+p for p in
            ('accepted-*','spatial-*','published-*','spin-values','load-*','endpoint-error')]),
        ('constraint-probe-1', ['*/output/fault-labels-*']),
        ('constraint-probe-2', ['*/output/fault-labels-*']),
        ('scalar', ['*/output/coefficients-*','*/output/publication-*']),
    ]:
        a,b = (records(root/name,patterns) for root in (args.before,args.after))
        assert a and a.keys() == b.keys(), name
        for path in sorted(a):
            assert a[path] == b[path], path
        print(f'{name}: {len(a)} physical output files byte-identical')
    for case, log in [
        *((f'mature-transport/{name}','run.log') for name in ('clean','mpi','newton','retry','spin-order-1','spin-order-2')),
        *((f'mature-checkpoint/{name}','log') for name in ('picard','newton','retry','same-version')),
    ]:
        a,b = (batches(root/case/log) for root in (args.before,args.after))
        assert a == b,case
        print(case, 'SSPRK3 substeps across attempts:', a)
    assert batches(args.after/'mature-checkpoint/cross-version/log') == batches(args.before/'mature-checkpoint/same-version/log')


if __name__ == '__main__':
    main()
