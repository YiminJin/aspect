"""One fresh private Simulator solve in a named, absent destination."""
from pathlib import Path
import argparse
import shutil
import subprocess
import time
import sys
import os
import signal

import numpy as np
import reference as ref

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("work",type=Path)
parser.add_argument("name")
parser.add_argument("route",choices=("cut","nodal"))
parser.add_argument("n",type=int)
parser.add_argument("edges",type=int)
parser.add_argument("order",type=int)
parser.add_argument("--ranks",type=int,default=1)
parser.add_argument("--panels",type=int,default=4)
parser.add_argument("--fd",action="store_true")
parser.add_argument("--steps",type=int,default=1)
parser.add_argument("--retry",action="store_true")
parser.add_argument("--clean",action="store_true")
parser.add_argument("--resume")
parser.add_argument("--tol",default="1e-13")
parser.add_argument("--mpa",type=float,default=55.)
args = parser.parse_args()
ref.amplitude = args.mpa*1.e6
w = args.work.resolve()
case = w/args.name
case.mkdir()
n = args.n
(case/"panels").write_text(f"{args.panels}\n")
dt = .125 if args.clean else .25
(case/"case.txt").write_text(f"{n} {args.edges} {args.order} {int(args.route=='cut')} {int(args.fd)}\n")
(case/"amplitude").write_text(f"{ref.amplitude}\n")
np.savetxt(case/"load.txt",ref.weak_load(n,24))
deck = f"""include {Path.cwd()}/benchmarks/growing_fault/nodal_friction/base.prm
set Additional shared libraries = {Path.cwd()}/build-handoff/final/pilot/libnodal_pilot.release.so, {w}/operator/libfracture_rows.release.so
set Output directory = output
set End time = .5
set Surface pressure = 70000000
set Maximum first time step = {dt}
set Maximum time step = {dt}
set Maximum relative increase in time step = 0
set Nonlinear solver tolerance = {args.tol}
subsection Termination criteria
 set Termination criteria = end step
 set End step = {args.steps}
end
subsection Solver parameters
 set Growing fault linear solver = direct
end
subsection Geometry model
 subsection Box
  set X extent = 1
  set Y extent = .5
  set X repetitions = {n}
  set Y repetitions = {n//2}
 end
end
subsection Initial composition model
 subsection Function
  set Function expression = 0;0;95000000;0
 end
end
subsection Phase field
 set Length scale = .03125
 set Fracture energy = 5000
end
subsection Material model
 set Model name = straight band
 subsection Phase field fault
  set Cell quadrature order = {args.order}
  set Shear modulus = {ref.G:.17g}
  set Cohesion = 85000000
  set Viscosity = 1e100
  set Friction normal stress = prescribed constant
  set Resistance law = signed curve rate and state
  set Reference friction coefficient = .75
  set Direct effect = .0137
  set Evolution effect = .01
  set Reference speed = 1e-6
  set Slip distance = 1e-6
  set Radiation damping = 4203173.4
  set Initial age = 1
 end
end
subsection Postprocess
 set List of postprocessors =
end
"""
if args.retry:
    deck += """
subsection Time stepping
 set List of model names = repeat band step
end
"""
if args.steps>1:
    deck += """
subsection Checkpointing
 set Steps between checkpoint = 1
end
"""
if args.resume:
    shutil.copytree(w/args.resume/"output/restart/02",case/"output/restart/02")
    deck += """
set Resume computation = true
subsection Checkpointing
 set Resume checkpoint = 2
end
"""
(case/"band.prm").write_text(deck)
start = time.monotonic()
command = ["mpirun","--bind-to","none","-np",str(args.ranks),sys.executable,
           Path(__file__).resolve().with_name("time_rank.py"),w/"experiment/aspect-release","band.prm"]
with (case/"run.log").open("w") as log:
    process = subprocess.Popen(command,cwd=case,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    try:
        status = process.wait(timeout=480)
    except subprocess.TimeoutExpired:
        os.killpg(process.pid,signal.SIGTERM)
        process.wait()
        status = 124
duration = time.monotonic()-start
(case/"cost").write_text(f"{args.ranks} {duration:.5f} {status}\n")
print(args.name, status, f"{duration:.3f}", flush=True)
raise SystemExit(status)
