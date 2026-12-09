"""Run the five-vertex transport-on Picard checkpoint and Newton continuation."""
import argparse
import math
from pathlib import Path
import sys

repo = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(repo/'benchmarks/fixed_fault/coupled_newton'))
from check import (NEWTON, PICARD, REJECT_FIRST, SAVE, check_clocks, compare_step,
                   fault, run, scheme, solver_trace)


def compare_coefficients(left, right, step):
    """Require exact xx, yy and xy DG coefficients, keyed by cell and local index."""
    def read(out):
        values = {}
        with (out/f'coefficients-{step}-0').open() as f:
            assert float(next(f).split()[0]) == step*.0125
            for row in f:
                cell, field, _, *numbers = row.split()
                if field in ('stress_xx','stress_yy','stress_xy'):
                    v = list(map(float,numbers[4:]))
                    assert len(v) == 9 and all(map(math.isfinite,v))
                    for i, value in enumerate(v):
                        key = (cell,field,i)
                        assert key not in values
                        values[key] = value
        assert values
        return values
    assert read(left) == read(right)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('build', type=Path)
    parser.add_argument('mpiexec')
    parser.add_argument('--prior', type=Path, help='Use the identical Stage A checkpoint in the new reader')
    args = parser.parse_args()
    side = args.build.resolve()
    prefix = side / 'prefix'
    root = side / 'mature-checkpoint'
    root.mkdir()
    example = prefix / 'benchmarks/fixed_fault/curved_mature/curved_mature.prm'
    plugins = [side/'newton/libmature_newton_probe.release.so',side/'layered/liblayered_moving_fault.release.so',
               side/'test-plugins/libexplicit_dg_compositions.release.so']
    settings = """subsection Mesh refinement
  set Initial global refinement = 2
end
subsection Postprocess
  set List of postprocessors = moving fault samples, mature fault statistics, accepted section tractions, DG coefficient samples
end
""" + fault("""set Normal traction filter length = .2
set Record section tractions = true
set Initial slip rate = .02
set Minimum speed = .005""")
    common = dict(root=root, prefix=prefix, mpiexec=args.mpiexec)
    picard = run('picard',example,plugins,settings=settings+scheme(PICARD)+SAVE,**common)
    check_clocks(picard,[0,1,2])
    solver_trace(picard,PICARD,'Picard',[0,1,2])
    newton = settings+scheme(NEWTON)
    clean = run('newton',example,plugins,settings=newton,**common)
    retried = run('retry',example,[*plugins,side/'test-plugins/libfixed_fault.release.so'],
                  settings=newton+REJECT_FIRST,**common)
    for out, attempts in [(clean,[0,1,2]),(retried,[0,1,1,2])]:
        check_clocks(out,[0,1,2])
        solver_trace(out,NEWTON,'coupled Newton',attempts)
    for step in range(3):
        compare_step(picard,clean,step)
        compare_step(clean,retried,step,exact=True)
        compare_coefficients(clean,retried,step)
        if args.prior:
            for name in ("picard","newton","retry"):
                old = args.prior.resolve()/"mature-checkpoint"/name/"output"
                compare_step(old,root/name/"output",step,exact=True)
                compare_coefficients(old,root/name/"output",step)
    checkpoints = [('same-version',picard)]
    if args.prior:
        checkpoints.append(('cross-version',args.prior.resolve()/'mature-checkpoint/picard/output'))
    for name, checkpoint in checkpoints:
        out = run(name,example,plugins,settings=newton,checkpoint=checkpoint,**common)
        check_clocks(out,[2])
        solver_trace(out,NEWTON,'coupled Newton',[2])
        compare_step(picard,out,2)
        if args.prior:
            old = args.prior.resolve()/'mature-checkpoint/same-version/output'
            compare_step(old,out,2,exact=True)
            compare_coefficients(old,out,2)


if __name__ == '__main__':
    main()
