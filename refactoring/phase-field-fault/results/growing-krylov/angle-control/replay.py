"""Compare an angle-only perturbation of a copied direct checkpoint to the independent Krylov run."""
import argparse
import csv
import os
from pathlib import Path
import shutil
import subprocess
import sys

p = argparse.ArgumentParser(description=__doc__)
for name in ('aspect', 'remesh_plugin', 'angle_plugin', 'direct', 'krylov', 'destination'):
    p.add_argument(name, type=lambda v: Path(v).resolve())
p.add_argument('--mpiexec', default='mpiexec')
args = p.parse_args()
args.destination.mkdir(parents=True)
out = args.destination/'output'
restart = out/'restart'
restart.mkdir(parents=True)
shutil.copytree(args.direct/'output/restart/02', restart/'02')
(restart/'last_good_checkpoint.txt').write_text('02\n')
old, new = [list(csv.DictReader((d/'output/sections-0001.csv').open())) for d in (args.direct, args.krylov)]
if [(r['section'], r['formed']) for r in old] != [(r['section'], r['formed']) for r in new]:
    raise ValueError('Different strip identities or formed flags at 5 ms')
(out/'5ms-angles.txt').write_text(''.join(f"{a['section']} {a['beta']} {b['beta']}\n" for a, b in zip(old, new)))
parameter_file = args.destination/'input.prm'
parameter_file.write_text((args.direct/'input.prm').read_text() + f"""
set Resume computation = true
set Output directory = {out}
set Additional shared libraries = {args.remesh_plugin}, {args.angle_plugin}
subsection Postprocess
  set List of postprocessors = phase field fault history, growing remesh history, substitute saved strip angles
end
""")
env = dict(os.environ, OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', DEAL_II_NUM_THREADS='1')
with (args.destination/'log').open('w') as log:
    subprocess.run([args.mpiexec, '-np', '2', args.aspect, parameter_file],
                   cwd=args.destination, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
checker = Path(__file__).resolve().parents[5]/'benchmarks/growing_fault/check_midpoint_solvers.py'
subprocess.run([sys.executable, '-B', checker, 'compare', args.krylov/'output', out, '--from-step', '2'],
               env=env, check=True)
