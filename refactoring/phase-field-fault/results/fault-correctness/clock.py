"""Check accepted cohesive clocks, Cartesian motion, signed slip and station ages."""
from pathlib import Path
import os
import shutil
import subprocess
import sys
import numpy as np

pilot = Path('benchmarks/growing_fault/nodal_friction').resolve()
sys.path.insert(0, str(pilot))
from signed_reference import age, SEED
from run import KNOT

exe, deck, root = map(Path, sys.argv[1:4])
baseline = '--baseline' in sys.argv
root.mkdir()


def position(time):
    return np.array([.613+.125*time, .197])+KNOT[:, None]/np.sqrt(2.)


def check(out, step, time, slip, ages):
    clock = np.loadtxt(out/f'clock-{step}', max_rows=1)
    np.testing.assert_allclose(clock, [time, step], atol=1e-15, rtol=0)
    state = np.loadtxt(out/f'clock-{step}', skiprows=1, max_rows=4)
    np.testing.assert_allclose(state[:, :2], position(time), atol=5e-16, rtol=0)
    np.testing.assert_allclose(state[:, 2], slip, atol=1e-15, rtol=0)
    np.testing.assert_allclose(np.loadtxt(out/f'clock-{step}', skiprows=5), ages, atol=1e-14, rtol=0)
    count = 0
    for file in out.glob(f'points-{step:04d}-r*.csv'):
        x, y, segment, xi = np.loadtxt(file, delimiter=',', skiprows=1, usecols=(2,3,5,6), unpack=True)
        use = segment >= 0
        left = segment[use].astype(int)
        station = (x[use]+y[use]-sum(position(time)[0]))/np.sqrt(2.)
        np.testing.assert_allclose(KNOT[left]+xi[use]*np.diff(KNOT)[left], station, atol=1e-14, rtol=0)
        count += len(left)
    assert count > 0


for ranks in (1, 2):
    def run(name, start=.02, restart=None, extra='', steps=2):
        work = root/f'{name}-{ranks}'
        work.mkdir()
        out = work/'output'
        env = os.environ.copy()
        if restart:
            shutil.copytree(restart/'restart/02', out/'restart/02')
            env['EARLIEST_CURVE'] = str(start+.01)
            extra += '\nset Resume computation = true\nsubsection Checkpointing\n set Resume checkpoint = 2\nend\n'
        param = work/'case.prm'
        param.write_text(f'''include {deck}
set Start time = {start}
set End time = {start+.01*steps}
set Output directory = {out}
subsection Checkpointing
 set Steps between checkpoint = 1
 set Number of checkpoints to keep = 4
end
{extra}''')
        with (work/'log').open('w') as log:
            result = subprocess.run(['mpirun', '-np', str(ranks), exe, param], env=env, stdout=log,
                                    stderr=subprocess.STDOUT, timeout=120)
        log = (work/'log').read_text(errors='replace')
        if baseline and restart:
            assert result.returncode and 'Provider queried before accepted time.' in log
            return
        assert result.returncode == 0, work
        if name == 'repeat':
            assert log.count('Repeating the current time step') == 1
        if name == 'refined':
            assert log.count('Number of active cells:') >= 2
        g = np.polynomial.legendre.leggauss(8)[0]
        xi = np.concatenate([(i+.5*(g+1))/4 for i in range(4)])
        theta = np.concatenate([(1-xi)*a+xi*b for a,b in zip(SEED, SEED[1:])])
        slip = np.zeros(4)
        if not restart:
            check(out, 0, 0. if baseline else start, slip, theta)
        for i in range(1,steps+1):
            folder = restart if restart and i == 1 else out
            nodes = np.loadtxt(folder/f'nodes-{i}.csv', delimiter=',', skiprows=1)
            time = start+.01*i
            np.testing.assert_allclose(nodes[:,1:3], position(time-.005), atol=5e-16, rtol=0)
            np.testing.assert_allclose(nodes[:,3:5], position(time), atol=5e-16, rtol=0)
            rates = nodes[:,5]
            slip += .01*rates
            speed = np.concatenate([(1-xi)*a+xi*b for a,b in zip(rates, rates[1:])])
            theta = age(speed, theta, .01)
            check(folder, i, time, slip, theta)
        print(work.name, 'steps', steps, flush=True)
        return out

    clean = run('clean')
    resumed = run('resumed', restart=clean)
    if not baseline:
        retry = run('repeat', extra='subsection Time stepping\n set List of model names = repeat nodal step\nend')
        for i in (1, 2):
            for file in [f'nodes-{i}.csv', f'ages-{i}.csv', f'clock-{i}',
                         *[f'points-{i:04d}-r{j}.csv' for j in range(ranks)]]:
                assert (retry/file).read_bytes() == (clean/file).read_bytes(), file
                if i == 2:
                    assert (resumed/file).read_bytes() == (clean/file).read_bytes(), file
        run('zero', start=0., steps=1)
        run('refined', steps=0, extra='''subsection Mesh refinement
 set Initial adaptive refinement = 1
 set Coarsening fraction = 0
 set Strategy = minimum refinement function
 subsection Minimum refinement function
  set Function expression = 1
 end
end''')
