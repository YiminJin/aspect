"""Check a nonzero partition-face action, then apply the existing keyed midpoint comparison."""
import argparse
from pathlib import Path
import subprocess
import sys
from check import check, table

p=argparse.ArgumentParser(description=__doc__)
p.add_argument('serial',type=Path)
p.add_argument('parallel',type=Path)
args=p.parse_args()
for output in (args.serial,args.parallel):
    # The right slab responds to a left-wall perturbation. The stale parent
    # predicts a different rate, integrated momentum and direction there.
    check(output,False,False)
parts=[table(args.parallel,f'points-0001-r{rank}.csv',('cell','q')) for rank in range(2)]
owners=[{v['section'] for v in part.values()} for part in parts]
if owners not in ([{0.},{1.}],[{1.},{0.}]):
    raise ValueError(f'Need one slab per rank, got {owners}')
print(f'Mechanical face at x=1 m separates owners of strips {owners}')
comparator=Path(__file__).resolve().parents[1]/'check_midpoint_solvers.py'
subprocess.run([sys.executable,comparator,'compare',args.serial,args.parallel],check=True)
