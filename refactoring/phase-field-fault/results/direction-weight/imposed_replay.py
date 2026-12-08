"""Replay both 5 ms remesh trajectories, imposing all 18 angles on every call."""
import argparse
import csv
import os
from contextlib import redirect_stdout
from pathlib import Path
import subprocess
import sys

repo = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(repo/'benchmarks/growing_fault'))
from check_linear_backends import compare


def sections(source, step):
    with (source/f'sections-{step:04}.csv').open() as f:
        return {int(r['section']): r['beta'] for r in csv.DictReader(f)}


def install_schedule(source, out):
    maps = []
    for call in range(1,5):
        choices = [row.split() for row in (source/f'direction-{call}-choices').read_text().splitlines()]
        assert {int(r[1]) for r in choices} == set(range(13,18))
        assert all(int(r[0]) == 1 for r in choices)
        # The next call's incoming angles give the previous call's actual
        # post-gate result, even if the optimizer's proposal was discarded.
        incoming = sections(source,0)
        incoming.update({int(r[1]): r[2] for r in choices})
        maps.append(incoming)
    maps.append(sections(source,1))
    assert maps[0] == sections(source,0) and maps[-2] == maps[-1]
    for i, (before, after) in enumerate(zip(maps,maps[1:]),1):
        assert sorted(before) == sorted(after) == list(range(18))
        (out/f'direction-{i}-impose').write_text(''.join(
            f'{k} {before[k]} {after[k]}\n' for k in sorted(before)))


def verify_log(out, ranks):
    files = list(out.glob('direction-*-installed-r*'))
    assert len(files) == 4*ranks
    for call in range(1,5):
        schedule = (out/f'direction-{call}-impose').read_text().splitlines()
        for rank in range(ranks):
            logged = (out/f'direction-{call}-installed-r{rank}').read_text().splitlines()
            assert len(logged) == len(schedule) == 18
            for expect, actual in zip(schedule, logged):
                k, before, after = expect.split()
                j, incoming, _, installed = actual.split()
                assert k == j and float(incoming) == float(before) and float(installed) == float(after)


def verify_frames(source, observed, ranks, steps=(0,1)):
    for step in steps:
        names = [f'sections-{step:04}.csv']
        if step:
            names += ['balance-0001.csv', 'friction-pressure-0001.csv']
        names += [f'{table}-{step:04}-r{r}.csv' for table in ('fields','points') for r in range(ranks)]
        for name in names:
            assert (source/name).read_bytes() == (observed/name).read_bytes(), name


def cross_check(work, ranks):
    # Changing only the imposed trajectory must reproduce the original failure
    # within either executable, starting from the same parent.
    for build in ('base','new'):
        a,b = [work/f'{side}-schedule-{build}-{ranks}'/'output' for side in ('base','new')]
        verify_frames(a,b,ranks,steps=(0,))
        with (work/f'schedule-switch-{build}-{ranks}.compare').open('w') as f, redirect_stdout(f):
            try:
                compare(a,b)
            except SystemExit as error:
                first = str(error).splitlines()[0]
                assert first.startswith("0001 fields: value at ('25_0:', 4, 8)"), first
                print(error)
            else:
                raise AssertionError('Switching schedules should reproduce the stress discrepancy')
        print(f'{ranks} rank(s), {build} build: {first}')
    for side in ('base','new'):
        a,b = [work/f'{side}-schedule-{build}-{ranks}'/'output' for build in ('base','new')]
        for call in range(1,5):
            for rank in range(ranks):
                name = f'direction-{call}-r{rank}'
                assert (a/name).read_bytes() == (b/name).read_bytes(), name


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('capture_root', type=Path)
    parser.add_argument('work', type=Path)
    parser.add_argument('mpi')
    args = parser.parse_args()
    work = args.work.resolve()
    binary = work/'prefix/bin'
    binary.mkdir(parents=True,exist_ok=True)
    for folder in ('benchmarks','data'):
        os.symlink(repo/folder, binary.parent/folder)
    for build in ('base','new'):
        os.link(work/build/'aspect-directions',binary/f'aspect-{build}')
    for ranks in (1,2):
        for side,tag in [('base','base'),('new','remesh')]:
            source = args.capture_root/f'native-{tag}-{ranks}'/'output'
            first = args.capture_root/f'{side}-remesh-{ranks}'
            for build in ('base','new'):
                case = work/f'{side}-schedule-{build}-{ranks}'
                out = case/'output'
                out.mkdir(parents=True)
                install_schedule(source,out)
                inp = case/'input.prm'
                inp.write_text((first/'input.prm').read_text()+f'\nset End time = 0.005\nset Output directory = {out}\n')
                with (case/'log').open('w') as log:
                    subprocess.run([args.mpi,'-np',str(ranks),binary/f'aspect-{build}',inp],
                                   stdout=log,stderr=subprocess.STDOUT,check=True)
                verify_log(out,ranks)
                with (out/'balance-0001.csv').open() as f:
                    assert float(next(csv.DictReader(f))['time']) == .005
                assert len(list(out.glob('balance-*.csv'))) == 1
            a,b = [work/f'{side}-schedule-{build}-{ranks}'/'output' for build in ('base','new')]
            with (work/f'{side}-{ranks}.compare').open('w') as f, redirect_stdout(f):
                compare(a,b)
            verify_frames(a,b,ranks)
            verify_frames(first/'output',a,ranks)
            print(f'{ranks} rank(s), {side} schedule: passed original tolerances; parent and endpoint CSVs identical.')
        cross_check(work,ranks)


if __name__ == '__main__':
    main()
