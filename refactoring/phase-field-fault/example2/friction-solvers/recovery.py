"""Require an actual out-of-bracket trial, a clean half-step and a cross-algorithm continuation."""
import argparse
import csv
import os
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0,str(ROOT/"benchmarks/granite_fault_growth/amr"))
from trajectory import Case, compare, field_names, check_interval

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("exe",type=lambda s: Path(s).resolve())
p.add_argument("dest",type=lambda s: Path(s).resolve())
p.add_argument("--fraction",default=".0005")
args=p.parse_args()
args.dest.mkdir(parents=True,exist_ok=False)


def run(name,solver,first_dt,resume=None):
    case=args.dest/name
    case.mkdir()
    prm=f"""include {ROOT}/benchmarks/growing_fault/growing_seed.prm
set Maximum first time step = {first_dt}
set Maximum time step = .005
set Nonlinear solver failure strategy = cut timestep size
set End time = 1
set Output directory = output
subsection Solver parameters
  set Growing fault friction solver = {solver}
end
subsection Material model
  subsection Phase field fault
    set Reference friction coefficient = .2
  end
end
subsection Time stepping
  set List of model names = fault RSF
  subsection Fault RSF
    set Maximum slip fraction = {args.fraction}
    set Maximum logarithmic state change = 0
    set Report timestep limits = true
  end
end
subsection Checkpointing
  set Steps between checkpoint = 1
  set Number of checkpoints to keep = 4
end
subsection Termination criteria
  set Termination criteria = end step
  set End step = 2
end
"""
    if resume:
        shutil.copytree(resume/"restart/02",case/"output/restart/02")
        prm+="set Resume computation = true\nsubsection Checkpointing\n set Resume checkpoint = 2\nend\n"
    (case/"case.prm").write_text(prm)
    env=dict(os.environ,OMP_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1",DEAL_II_NUM_THREADS="1",MKL_NUM_THREADS="1")
    with (case/"log").open("w") as f:
        subprocess.run(["/opt/openmpi/5.0.6/bin/mpiexec","-n","2",args.exe,"case.prm"],cwd=case,
                       env=env,stdout=f,stderr=subprocess.STDOUT,check=True)
    return case/"output"


for label,other in (("safeguarded Newton","lagged state"),("lagged state","safeguarded Newton")):
    prefix=label.split()[0]
    retry=run(prefix+"-retry",label,.005)
    log=(retry.parent/"log").read_text()
    if "Midpoint friction rejected strip" not in log or "Trying to cut the current time step" not in log:
        raise ValueError(f"{retry}: missing no-bracket failure and cutback")
    with (retry/"balance-0001.csv").open() as f:
        dt=float(next(csv.DictReader(f))["time"])
    if not 0<dt<.005:
        raise ValueError(f"Unexpected accepted duration {dt}")
    clean=run(prefix+"-clean",label,dt)
    continued=run(prefix+"-restart",other,dt,resume=retry)
    reference=Case(retry)
    for folder,steps,identical in ((clean,[1,2],True),(continued,[2],False)):
        candidate=Case(folder)
        for step in steps:
            left=reference.load(step)
            right=candidate.load(step)
            compare(left,right,field_names(folder),strict=identical)
            end=float(left[3]["time"][0])
            parent=reference.load(step-1)
            start=0 if step==1 else float(parent[3]["time"][0])
            check_interval(candidate,parent[2],right[2],end-start)
    print(label,dt,"s first acceptance; clean fields, native history, ledger and switched restart passed")
