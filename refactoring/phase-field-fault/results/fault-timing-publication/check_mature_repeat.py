"""Replay an unshortened retry of the five-label, static-pressure mature Newton case."""
import argparse
import csv
from pathlib import Path
import re
import sys

root = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(root/'benchmarks/fixed_fault/coupled_newton'))
import check_prescribed as prescribed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('snapshot', 'repeat_plugin', 'mature_results'):
        parser.add_argument(name, type=lambda value: Path(value).resolve())
    args = parser.parse_args()
    prefix = args.snapshot/'prefix'
    plugins = [args.snapshot/'plugins'/('lib'+name+'.release.so')
               for name in ('mature_newton_probe', 'bp3_qd', 'layered_moving_fault')]
    extra = ('subsection Time stepping\n  set List of model names = function, repeat same duration\nend\n')
    out = prescribed.run('same-duration', prefix/'benchmarks/fixed_fault/fixed_fault.prm', plugins+[args.repeat_plugin],
                         root=args.mature_results, prefix=prefix, settings=prescribed.SETTINGS+prescribed.scheme(prescribed.NEWTON)+extra)
    log = (out.parent/'log').read_text()
    clocks = re.findall(r'^\*\*\* Timestep (\d+):\s+t=(\S+) seconds, dt=(\S+) seconds', log, re.M)
    observed = [(int(step), float(time), float(dt)) for step,time,dt in clocks]
    if observed != [(0,0.,0.), (1,.0125,.0125), (1,.0125,.0125), (2,.025,.0125)]:
        raise ValueError(f'Unexpected attempted clocks: {observed}')
    if log.count('Same-duration repeat retained the accepted material and old fields.') != 1 or log.count('   Postprocessing:') != 3:
        raise ValueError('Expected one unchanged parent on rejection and three accepted frames.')
    with (out/'material-0-surface-0.csv').open() as stream:
        initialized = list(csv.DictReader(stream))
    assert len(initialized) == 5 and all(float(row['slip']) == 0 and float(row['Theta_s']) == 10. for row in initialized)
    prescribed.check_frames(out, 1, [0,1,2])
    for step in range(3):
        prescribed.compare_outputs(args.mature_results/'prescribed/newton/output', out, step, exact=True)
    print(f'Accepted zero-duration initialization and two positive steps after attempts {observed}.')


if __name__ == '__main__':
    main()
