"""Prepare or run the matched granite comparisons using the archived compact observer."""
import argparse
import hashlib
import os
import shutil
import shlex
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
HERE = Path(__file__).resolve().parent
DEFAULT_REF = HERE
BASE_HASH = "f0e2464465da394e04ed45542ef4411cbc8ddff223fc428b9cdc04d685f71de2"
METHODS = {"newton":"safeguarded Newton", "lagged":"lagged state"}


def observer(work, aspect_dir):
    src = work / "observer-src"
    src.mkdir(parents=True,exist_ok=True)
    original = ROOT / "benchmarks/granite_fault_growth/compact_history"
    shutil.copyfile(original / "CMakeLists.txt", src / "CMakeLists.txt")
    # Preserve the compact history. Add the accepted constitutive age and the
    # strip angle so both solver histories can be tested across a checkpoint.
    code = (original / "granite_history.cc").read_text()
    for old, new in [('xi,formed,V,slip', 'xi,formed,V,slip,age_s,beta'),
                     ("<< strip.slip << '\\n'", "<< strip.slip << ',' << material.friction().state().at(k) << ',' << strip.angle << '\\n'")]:
        if code.count(old)!=1:
            raise ValueError(f"Unexpected compact observer at {old}")
        code = code.replace(old,new)
    (src / "granite_history.cc").write_text(code)
    subprocess.run(["cmake","-S",src,"-B",work/"observer","-DAspect_DIR="+str(aspect_dir.resolve())],check=True)
    subprocess.run(["cmake","--build",work/"observer","-j1"],check=True)


def launch(args):
    work=args.work.resolve()
    src=args.archive.resolve()/"granite_observed.prm"
    if hashlib.sha256(src.read_bytes()).hexdigest()!=BASE_HASH:
        raise ValueError(f"Unexpected frozen input {src}")
    case = work/args.name
    case.mkdir(parents=True,exist_ok=False)
    shutil.copyfile(src,case/"base.prm")
    if args.restart:
        # ASPECT resumes the pending interval recorded by the parent. Copy both
        # the pointer and generations into an isolated destination.
        shutil.copytree(args.restart.resolve()/"output/restart",case/"output/restart")
    ceiling = args.cap_ms/1000
    # Hit the last archived physical stress frame (24.75 ms). The function
    # returns a ceiling, combined normally with RSF, AMR, growth and end time.
    requested=f"{ceiling:.17g}"
    if args.restart and args.end_ms>75:
        # For paired long continuations, retain an exact 75 ms cross-section.
        requested=f"if(time<0.07499999999999,min({requested},0.075-time),{requested})"
    target = f"if(time<29.99e-6,7.5e-6,if(time<0.02474999999999,min({ceiling:.17g},0.02475-time),{requested}))"
    prm=f"""include base.prm
set Additional shared libraries = {work/'observer/libgranite_history.release.so'}
set Output directory = output
set End time = {args.end_ms/1000:.17g}
set Resume computation = {str(bool(args.restart)).lower()}
set Maximum time step = {ceiling:.17g}
subsection Solver parameters
  set Growing fault friction solver = {METHODS[args.method]}
end
subsection Time stepping
  set List of model names = fault RSF, growing fault refinement, function
  subsection Function
    set Variable names = time
    set Function expression = {target}
  end
end
"""
    if args.restart:
        # Preserve an intermediate accepted state if an accelerating continuation
        # ends early. This controls output only; the timestep policy is unchanged.
        prm += "\nsubsection Checkpointing\n  set Steps between checkpoint = 8\n"
        if args.end_ms>75:
            # ASPECT writes after advancing to the following proposed clock.
            # A threshold just after 75 ms records the accepted 75 ms parent.
            prm += "  set Additional checkpoint times = 0.002, 0.010, 0.0750000000001\n"
        prm += "end\n"
    if args.proposal_safety is not None:
        prm += f"\nsubsection Time stepping\n  subsection Fault RSF\n    set Proposal safety factor = {args.proposal_safety:.17g}\n  end\nend\n"
    if args.end_step is not None:
        prm += f"\nsubsection Termination criteria\n  set Termination criteria = end time, end step\n  set End step = {args.end_step}\nend\n"
    (case/"run.prm").write_text(prm)
    env=dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", DEAL_II_NUM_THREADS="1")
    start=time.monotonic()
    with (case/"stdout").open("w") as f:
        result=subprocess.run([*shlex.split(args.launcher),args.binary.resolve(),"run.prm"],
                              cwd=case,env=env,stdout=f,stderr=subprocess.STDOUT)
    (case/"timing.txt").write_text(f"{time.monotonic()-start:.6f} {result.returncode}\n")
    result.check_returncode()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("build-observer","run"))
    parser.add_argument("--work",type=Path,default=ROOT/"build-growing-friction/granite")
    parser.add_argument("--aspect-dir",type=Path,default=ROOT/"build-6b/release")
    parser.add_argument("--archive",type=Path,default=DEFAULT_REF)
    parser.add_argument("--binary",type=Path,default=ROOT/"build-growing-friction/archive-krylov/aspect-release")
    parser.add_argument("--launcher",default="/opt/openmpi/5.0.6/bin/mpiexec -n 2",
                        help="MPI launcher and options for two ranks (e.g. 'ibrun -n 2').")
    parser.add_argument("--name")
    parser.add_argument("--method",choices=METHODS)
    parser.add_argument("--cap-ms",type=float)
    parser.add_argument("--proposal-safety",type=float,help="Shorter-step replay only: scale the next proposal, keeping the slip budget.")
    parser.add_argument("--end-ms",type=float,default=25.)
    parser.add_argument("--end-step",type=int,help="Stop on this accepted ASPECT step and checkpoint, e.g. to replay a bounded prefix.")
    parser.add_argument("--restart",type=Path,help="Run directory supplying its last_good_checkpoint.")
    args=parser.parse_args()
    if args.action=="build-observer":
        observer(args.work.resolve(),args.aspect_dir)
    elif args.name and args.method and args.cap_ms:
        launch(args)
    else:
        parser.error("run requires --name, --method and --cap-ms")


if __name__=="__main__":
    main()
