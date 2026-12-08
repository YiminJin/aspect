"""Run the prescribed-curve experiment or real DG phase initialization through the ordinary simulator."""
from argparse import ArgumentParser
import os
from pathlib import Path
import subprocess


def main():
    parser = ArgumentParser(description=__doc__)
    for key in ('aspect', 'plugin', 'destination'):
        parser.add_argument(key, type=lambda path: Path(path).resolve())
    parser.add_argument('--mpiexec', default='mpirun')
    parser.add_argument('--ranks', type=int, default=1)
    parser.add_argument('--spans', default='4,8,16,32,64')
    parser.add_argument('--quadrature', type=int, default=8)
    parser.add_argument('--repeats', type=int, default=7)
    parser.add_argument('--finite-profile', action='store_true')
    args = parser.parse_args()
    work = args.destination
    work.mkdir(parents=True, exist_ok=False)
    src = Path(__file__).resolve().parent
    text = (src / 'experiment.prm').read_text()
    if args.finite_profile:
        text += (src / 'finite_profile.prm').read_text().replace('include experiment.prm', '')
    else:
        text += f'''
subsection Postprocess
  subsection Prescribed curve experiment
    set Spans = {args.spans}
    set Quadrature order = {args.quadrature}
    set Cost repetitions = {args.repeats}
  end
end
'''
    text += f'\nset Output directory = {work}\nset Additional shared libraries = {args.plugin}\n'
    (work/'case.prm').write_text(text)
    command = ([args.mpiexec, '-np', str(args.ranks)] if args.ranks > 1 else []) + [args.aspect, 'case.prm']
    env = os.environ | dict.fromkeys(('DEAL_II_NUM_THREADS','OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'), '1')
    with (work/'log').open('w') as log:
        subprocess.run(command, cwd=work, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)


if __name__ == '__main__':
    main()
