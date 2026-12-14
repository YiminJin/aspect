"""Run one manufactured signed step. The checker exits nonzero on any failed gate."""
import argparse
from pathlib import Path
import resource
import time

import run

parser = argparse.ArgumentParser(description=__doc__)
for key in ("exe", "plugin", "directory"):
    parser.add_argument(key, type=Path)
parser.add_argument("--ranks", type=int, default=1)
parser.add_argument("--cells", type=int, default=64)
parser.add_argument("--duration", type=float, default=.01)
parser.add_argument("--speed", type=float, default=6.)
parser.add_argument("--retry", action="store_true")
parser.add_argument("--compare", type=Path)
parser.add_argument("--check-only", action="store_true")
parser.set_defaults(mode="signed-rsf", sense=1, solver="distributed Krylov", order=6,
                    projection_samples=False, align_source=False, mpi="mpiexec")
args = parser.parse_args()
run.H = args.duration/2
run.B = 1/(1+run.H*run.G/1.e8)
case = args.directory
if not args.check_only:
    start = time.monotonic()
    run.run(args)
    peak = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
    (case/"cost").write_text(f"{time.monotonic()-start} {peak}\n")

# The original interior probe hard-codes the 10 ms background. Only replace
# that analytic value for the shorter manufactured input. All budgets stand.
import check_finite_slip as checker
if args.duration != .01:
    text = Path(checker.__file__).read_text()
    text = text.replace("2500.125", "(2500/B)").replace("2499.875", "(5000-2500/B)")
    exec(compile(text, checker.__file__, "exec"), vars(checker))
dest = case/"checks"
failures = checker.measure(case, args.speed, dest, True, args.sense)
if args.compare:
    failures.extend(checker.compare_ranks(args.compare, case, dest))
if failures:
    raise SystemExit("Failed checks: "+", ".join(failures))
print("All signed checks passed", case.name)
