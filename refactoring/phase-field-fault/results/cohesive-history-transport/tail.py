"""Exercise an exact positive phase plateau and an interior receiver without seed optimization."""
import argparse
import os
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[4]


def run(args):
    args.work.mkdir(parents=True)
    for tail in (1e-4,1e-8,1e-12,1e-16,0.):
        case = args.work/f'{tail:g}'
        case.mkdir()
        # Continuous piecewise quadratic with zero derivative at x=1.
        # The plateau spans 1 <= x <= 1.5. The right cap anchors the fixed plane.
        deck = (ROOT/'benchmarks/growing_fault/growing_seed.prm').read_text()+f'''
set Additional shared libraries = {args.plugin}, {args.probe}
subsection Postprocess
  set List of postprocessors = phase field fault history, cohesive parent probe
end
set Output directory = {case}/output
set End time = .00375
set Maximum first time step = .00125
set Maximum time step = .00125
subsection Termination criteria
  set Termination criteria = end step
  set End step = 3
end
subsection Phase field
  set Crack geometry = CZM
end
subsection Initial composition model
  subsection Function
    set Function expression = 0;0;80;{tail:.17g} + .2*(max(0,1-x)^2+max(0,x-1.5)^2+max(0,y-.75)^2)
  end
end
subsection Boundary velocity model
  subsection Function
    set Function expression = .5+.02*(y-.5);0
  end
end
subsection Boundary composition model
  subsection Function
    set Function expression = 0;0;80;0
  end
end
subsection Material model
  subsection Phase field fault
    set Fix cohesive phase = true
    set Seed tangent angle = 0
    set Forward seed tip = 2,.5
    set Resistance law = linear dashpot
    set Dashpot impedance = 1000
  end
end
'''
        (case/'input.prm').write_text(deck)
        with (case/'run.log').open('w') as log:
            subprocess.run([args.aspect,'input.prm'],cwd=case,stdout=log,stderr=subprocess.STDOUT,
                           env=dict(os.environ,OMP_NUM_THREADS='1',DEAL_II_NUM_THREADS='1'),check=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('aspect','plugin','probe','work'):
        p.add_argument(name,type=lambda v:Path(v).resolve())
    run(p.parse_args())
