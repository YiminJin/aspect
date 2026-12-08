"""Write one baseline parent and compare both continuations to the clean candidate seed."""
import argparse
from pathlib import Path
import sys

repository = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(repository/'benchmarks/fixed_fault/curved_mature'))
from check_restart import run, SAVE
sys.path.insert(0, str(repository/'benchmarks/growing_fault'))
from check_linear_backends import compare

parser = argparse.ArgumentParser(description=__doc__)
for name in ('baseline_prefix', 'candidate_prefix', 'clean_output', 'destination'):
    parser.add_argument(name, type=lambda s: Path(s).resolve())
parser.add_argument('--mpiexec', default='mpiexec')
args = parser.parse_args()
args.destination.mkdir(parents=True)
deck = repository/'benchmarks/growing_fault/growing_seed.prm'
setup = """subsection Geometry model
 subsection Box
  set X repetitions = 8
  set Y repetitions = 4
 end
end
subsection Solver parameters
 set Growing fault linear solver = distributed Krylov
end
"""
kw = dict(root=args.destination, ranks=2, mpiexec=args.mpiexec)
parent = run('writer', deck, [], prefix=args.baseline_prefix,
             settings=setup+SAVE+'set End time = .005\n', **kw)
outputs = []
for name, prefix in [('baseline', args.baseline_prefix), ('candidate', args.candidate_prefix)]:
    resumed = run(name, deck, [], prefix=prefix, checkpoint=parent, settings=setup+'set End time = .015\n', **kw)
    print(f'{name} from generation 02 vs clean candidate')
    compare(args.clean_output, resumed, restart_step=2)
    outputs.append(resumed)
print('Candidate vs baseline from the identical 5 ms parent')
compare(*outputs, restart_step=2)
