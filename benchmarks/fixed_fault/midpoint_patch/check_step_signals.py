"""Check completion notifications at ASPECT's ordinary Newton and Picard entries."""
import argparse
import os
from pathlib import Path
import re
import subprocess

root = Path(__file__).resolve().parents[3]
bench = root / 'benchmarks'
base = bench / 'growing_fault'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ('aspect', 'plugin', 'destination'):
        parser.add_argument(arg, type=lambda s: Path(s).resolve())
    parser.add_argument('--mpiexec', default='mpiexec')
    parser.add_argument('--retry-plugin', type=lambda s: Path(s).resolve())
    parser.add_argument('--ranks', type=int, default=1)
    args = parser.parse_args()
    env = os.environ | dict.fromkeys(('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'DEAL_II_NUM_THREADS'), '1')
    env['ASPECT_SOURCE_DIR'] = str(root)
    args.destination.mkdir(parents=True, exist_ok=False)
    newton = 'single Advection, iterated Newton Stokes'
    picard = 'single Advection, iterated Stokes'

    def run(name, source, settings, expected, growing=False, fails=False, retry=False):
        case = args.destination / name
        case.mkdir()
        post = 'phase field fault history, ' if growing else ''
        libraries = f'{args.plugin}, {args.retry_plugin}' if retry else str(args.plugin)
        (case / 'case.prm').write_text(f"""include {source}
set Additional shared libraries = {libraries}
set Output directory = {case}/output
subsection Postprocess
  set List of postprocessors = {post}fault step signals
end
"""+settings)
        cmd = ([args.mpiexec, '-np', str(args.ranks)] if args.ranks > 1 else []) + [args.aspect, 'case.prm']
        with (case / 'log').open('w') as log:
            proc = subprocess.run(cmd, env=env, cwd=case, stdout=log, stderr=subprocess.STDOUT, timeout=120)
        log = (case / 'log').read_text()
        rows = [(int(step), int(iters), int(success)) for step,iters,success in
                re.findall(r'Step probe completion (\d+) (\d+) (\d+)', log)]
        if (proc.returncode != 0) != fails or [r[0] for r in rows] != expected or any(not r[2] for r in rows):
            raise ValueError(f'{name} exit {proc.returncode}, notifications {rows}, see {case}/log')
        if fails and 'nonlinear solver in the current timestep failed to converge' not in log:
            raise ValueError(f'{name} missed the nonlinear failure path, see {case}/log')
        if fails and list((case / 'output').glob('*-0001*.csv')):
            raise ValueError(f'{name} published a failed step')
        if name in ('mature-one','growing-one') and rows[-1][1] != 1:
            raise ValueError(f'{name} missed the last permitted correction')
        accepted = [int(step) for step in re.findall(r'Step probe accepted (\d+)', log)]
        if accepted != list(dict.fromkeys(expected)):
            raise ValueError(f'{name} accepted {accepted}, completions {rows}')
        if retry and log.count('Repeating the current time step') != 1:
            raise ValueError(f'{name} missed the physical rejection')
        print(name, rows, 'accepted', accepted, flush=True)

    patch = Path(__file__).with_name('patch.prm')
    run('mature-one', patch, f'set Nonlinear solver scheme = {newton}\nset Max nonlinear iterations = 1\n', [0, 1])
    run('mature-picard', patch, f'set Nonlinear solver scheme = {picard}\n', [0, 1])
    # Match the existing one- and two-correction manufactured cases.
    for name, phase, fail in [('growing-one', 1e-7, False), ('growing-two', 1e-4, True)]:
        settings = f"""
subsection Material model
  subsection Phase field fault
    set Forward seed tip = 2,.5
    set Seed tangent angle = 0
  end
end
subsection Initial composition model
  subsection Function
    set Function expression = 0;0;100*x*y;{phase}
  end
end
subsection Solver parameters
  set Growing fault linear solver = direct
end
subsection Termination criteria
  set Termination criteria = end step
  set End step = 1
end
set Max nonlinear iterations = 1
set Maximum first time step = .005
set Nonlinear solver tolerance = 1e-9
set Nonlinear solver failure strategy = abort program
"""
        run(name, base/'growing_seed.prm', settings, [0] if fail else [0, 1], growing=True, fails=fail)
    if args.retry_plugin:
        settings = f"""set Nonlinear solver scheme = {newton}
set End time = .025
subsection Time stepping
  set List of model names = function, reject long first fault step
  subsection Function
    set Function expression = if(time==0,.025,.0125)
  end
end
"""
        run('solved-and-repeated', bench/'fixed_fault/stationary.prm', settings, [0,1,1,2], retry=True)
    run('ordinary-newton', root/'tests/simple_incompressible.prm',
        f'set Nonlinear solver scheme = {newton}\nset End time = 0\n'
        'subsection Mesh refinement\n  set Initial global refinement = 2\n  set Initial adaptive refinement = 0\nend\n',
        [0])


if __name__ == '__main__':
    main()
