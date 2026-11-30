"""Exercise mature station prescriptions across old and new ASPECT checkpoints."""
import argparse
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import zlib

ROOT = Path(__file__).resolve().parents[4]
MATURE = ROOT / 'benchmarks/fixed_fault/fixed_fault.prm'
GROWING = ROOT / 'benchmarks/growing_fault/growing_seed.prm'
SIGNATURE = b'Mature prescribed slip speeds v1'
INCOMPATIBLE = 'Prescribed slip speeds differ from the mature fault checkpoint'
REQUIRES_TRACE = 'Slip speed prescription requires a boundary-spanning mature fault'

# Five material IDs on a vertical trace. A nonzero shear traction on the
# open boundary supplies a pressure datum. Keep the profile for every clock.
SETUP = """set Nonlinear solver scheme = single Advection, iterated Newton Stokes
subsection Material model
  subsection Phase field fault
    set Fault geometry = boundary spanning
    set Fit trace to phase = false
    set Fault vertices = 0,0; 0,.25; 0,.5; 0,.75; 0,1
    set Record section tractions = true
    set Reference speed = 1e-9
    set Initial slip rate = 2e-9
    set Evolution effect = 0
    set Background shear traction = 3.1
    set Radiation damping = 1e8
  end
end
subsection Checkpointing
  set Steps between checkpoint = 1
  set Number of checkpoints to keep = 4
end
subsection Postprocess
  set List of postprocessors = BP3 first event profiles
  subsection BP3 profiles
    set Time interval = 0
  end
end
"""


def material(settings):
    return f'subsection Material model\n subsection Phase field fault\n{settings}\n end\nend\n'


def prescribe(start):
    return material(f'set Slip speed prescription = BP3 deep creep\nset Deep creep start arclength = {start}')


def run(root, name, exe, plugin, end, settings='', seed=None, error=None, growing=False):
    case = root/name
    case.mkdir()
    out = case/'out'
    if seed:
        # Restore only accepted step 1 into a new directory.
        shutil.copytree(seed/'restart/02', out/'restart/02')
        settings += 'set Resume computation = true\nsubsection Checkpointing\n set Resume checkpoint = 2\nend\n'
    deck = GROWING if growing else MATURE
    (case/'run.prm').write_text(f'include {deck}\nset Output directory = {out}\n'
                                f'set Additional shared libraries = {plugin}\nset End time = {end}\n' +
                                ('' if growing else SETUP) + settings)
    with (case/'log').open('w') as stream:
        result = subprocess.run([exe, 'run.prm'], cwd=case, stdout=stream, stderr=subprocess.STDOUT,
                                env=os.environ | dict(OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1',
                                                      DEAL_II_NUM_THREADS='1', MKL_NUM_THREADS='1'))
    if error:
        if not result.returncode or error not in ' '.join((case/'log').read_text().split()):
            raise ValueError(f'{case}: expected rejection with {error!r}')
        if list(out.glob('fault-profile-*.txt')) or list(out.glob('points-*.csv')):
            raise ValueError(f'{case}: an incompatible input published an accepted profile')
        print(name, 'rejected before output:', error, flush=True)
    else:
        result.check_returncode()
    return out


def profile(directory, step):
    path = directory/f'fault-profile-{step:07d}.txt'
    lines = path.read_text().splitlines()
    clock = float(lines[0].split()[-1])
    columns = lines[2].split()
    rows = {int(line.split()[0]): tuple(map(float, line.split()[1:])) for line in lines[3:]}
    if set(rows) != set(range(5)) or len(lines) != len(rows)+3 or clock != step*.0125:
        raise ValueError(f'{path}: invalid accepted IDs or clock {clock}')
    return columns, rows


def compare(left, right, step):
    cols, rows = profile(left, step)
    others, observed = profile(right, step)
    if cols != others or rows != observed:
        raise ValueError(f'Unequal {step} station frame from {left} and {right}')
    print(right.parent.name, f'at {step*.0125:g} s: all {len(rows)} IDs match in {cols[1:]}', flush=True)


def check_signature(out, present):
    saved = zlib.decompress((out/'restart/02/resume.z').read_bytes()[16:])
    if b'Mature fault trace v1' not in saved or (SIGNATURE in saved) != present:
        raise ValueError(f'{out}: wrong step-1 checkpoint signature')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ['old_exe', 'old_plugin', 'exe', 'plugin', 'directory']:
        p.add_argument(name, type=lambda x: Path(x).resolve())
    args = p.parse_args()
    if hashlib.sha256(args.old_exe.read_bytes()).digest() == hashlib.sha256(args.exe.read_bytes()).digest():
        raise ValueError('Supply an identified pre-prescription ASPECT checkpoint writer')
    args.directory.mkdir(parents=True, exist_ok=False)
    old = run(args.directory, 'old-free-seed', args.old_exe, args.old_plugin, '.0125')
    check_signature(old, False)
    def current(name, end, **kw):
        return run(args.directory, name, args.exe, args.plugin, end, **kw)

    free = current('free-clean', '.025')
    compare(old, free, 1)
    for name, settings in [('default', ''), ('all-free-rule', prescribe(2))]:
        resumed = current(f'legacy-{name}', '.025', settings=settings, seed=old)
        compare(free, resumed, 2)
    mixed = current('mixed-clean', '.025', settings=prescribe(.5))
    check_signature(mixed, True)
    continued = current('mixed-continued', '.025', settings=prescribe(.5), seed=mixed)
    compare(mixed, continued, 2)

    current('legacy-to-prescribed', '.025', settings=prescribe(.5), seed=old, error=INCOMPATIBLE)
    current('prescribed-to-free', '.025', seed=mixed, error=INCOMPATIBLE)
    current('moved-cutoff', '.025', settings=prescribe(.75), seed=mixed, error=INCOMPATIBLE)
    current('invalid-speed', '.0125', settings=prescribe(.5) + material('set Minimum speed = 1.5e-9'),
            error='Invalid prescribed slip speed at material ID 2')
    current('unsupported-growing', '.005', settings=material('set Slip speed prescription = BP3 deep creep'),
            growing=True, error=REQUIRES_TRACE)
    growing_reference = run(args.directory, 'old-growing', args.old_exe, args.old_plugin, '.005', growing=True)
    growing_free = current('growing-none', '.005', settings=material('set Slip speed prescription = none'),
                           growing=True)
    for filename in ('points-0000-r0.csv', 'sections-0000.csv', 'points-0001-r0.csv',
                     'sections-0001.csv', 'balance-0001.csv'):
        if (growing_free/filename).read_bytes() != (growing_reference/filename).read_bytes():
            raise ValueError(f'Growing control changed {filename}')
    print('growing-none matched pre-prescription growing native points, sections and balance', flush=True)


if __name__ == '__main__':
    main()
