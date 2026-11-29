"""Write a fresh ASPECT input and export native stress after manufactured translations."""
import argparse
import os
from pathlib import Path
import subprocess

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('aspect', type=Path)
p.add_argument('plugin', type=Path)
p.add_argument('destination', type=Path)
p.add_argument('--level', type=int, default=2)
p.add_argument('--hanging', action='store_true')
p.add_argument('--donor-clock', action='store_true')
p.add_argument('--ranks', type=int, choices=(1, 2), default=1)
p.add_argument('--mpiexec', default='mpiexec', help='MPI launcher matching the ASPECT installation')
a = p.parse_args()
D = a.destination.resolve()
D.mkdir(parents=True, exist_ok=False)
entries = [f'include {Path(__file__).resolve().with_name("probe.prm")}',
           f'set Additional shared libraries = {a.plugin.resolve()}', 'set Output directory = output']
if a.hanging:
    # Eight fine cells upwind of x=1/2, eight coarse downwind.
    entries += ['subsection Geometry model', '  subsection Box', '    set X repetitions = 10', '    set X extent = 2.5',
                '    set Y repetitions = 1', '  end', 'end', 'subsection Mesh refinement',
                '  set Initial global refinement = 1', '  set Strategy = maximum refinement function',
                '  subsection Maximum refinement function', '    set Coordinate system = cartesian',
                '    set Coarsen cells above maximum = false',
                '    set Function expression = if(x<0.5,1,0)', '  end', 'end']
else:
    entries += ['subsection Mesh refinement', f'  set Initial global refinement = {a.level}', 'end']
if a.donor_clock:
    if a.level != 5 or a.hanging:
        raise ValueError('PF4 replay requires the uniform 32 by 64 mesh')
    entries += ['subsection Postprocess', '  set Stress pulse fixture intervals = 103', 'end']
(D/'case.prm').write_text('\n'.join(entries)+'\n')
mpi = [a.mpiexec, '-n', str(a.ranks)] if a.ranks != 1 else []
env = dict(os.environ, OMP_NUM_THREADS='1', DEAL_II_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1')
with (D/'run.log').open('w') as log:
    subprocess.run([*mpi, a.aspect.resolve(), 'case.prm'], env=env, cwd=D,
                   stdout=log, stderr=subprocess.STDOUT, check=True)
