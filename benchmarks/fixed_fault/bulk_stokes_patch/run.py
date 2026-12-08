"""Run the positive-interval bulk comparison from the shared formed-reduction inputs."""
import argparse
import os
from pathlib import Path
import subprocess


HERE = Path(__file__).resolve().parent
BASE = HERE.parents[1] / "growing_fault/formed_reduction"


def run(args, profile, route, ranks):
    out = args.work / f"{profile}-{route}-{ranks}"
    out.mkdir(parents=True)
    phase = ".2" if profile == "uniform" else ".2*max(0,1-8*abs(y-.5))^2"
    speed = ".04" if profile == "uniform" else "1e-30"
    # During the uniform mature initialization the wall and slip gradients
    # have the same spin. The graded bootstrap uses the positive rate floor.
    route_material = ("set Slip speed prescription = patch kinematics\n"
                      "set Fault vertices = 0,.5; .3333333333333333,.5; .6666666666666666,.5; 1,.5\n"
                      "set Minimum speed = 1e-30\nset Background compression =\n"
                      if route == "mature" else
                      "set Forward seed tip = .84,.5\nset Target strip width = .34\nset Section quadrature order = 6\n"
                      "set Cohesion = 273.8612787525831\n")
    prm = out / "case.prm"
    prm.write_text(f"""include {BASE}/common.prm
include {BASE}/{route}.prm
set End time = .025
set Maximum first time step = .025
set Maximum time step = .025
set Pressure normalization = no
set Output directory = {out}
set Additional shared libraries = {args.plugin}
subsection Phase field
  set Length scale = .025
end
subsection Geometry model
  subsection Box
    set X repetitions = 8
    set Y repetitions = 8
  end
end
subsection Material model
  set Model name = bulk Stokes patch
  subsection Phase field fault
    set Resistance law = patch kinematics
    set Patch speed = {speed}
    {route_material}
  end
end
subsection Solver parameters
  set Growing fault linear solver = direct
end
subsection Initial composition model
  subsection Function
    set Function expression = 1+.3*y;1+.3*y;0;{phase}
  end
end
subsection Boundary composition model
  subsection Function
    set Function expression = 1+.3*y;1+.3*y;0;{phase}
  end
end
subsection Boundary velocity model
  subsection Function
    set Function expression = if(t==0,{speed}*y,.3*y);if(t==0,0,.3*x)
  end
end
subsection Postprocess
  set List of postprocessors = velocity statistics
end
""")
    env = os.environ | dict.fromkeys(("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "DEAL_II_NUM_THREADS"), "1")
    cmd = ([args.mpiexec, "-np", str(ranks)] if ranks > 1 else []) + [args.aspect, prm]
    with (out / "log").open("w") as log:
        status = subprocess.run(cmd, env=env, stdout=log, stderr=subprocess.STDOUT, timeout=180)
    if status.returncode:
        raise RuntimeError(f"ASPECT failed; see {out}/log")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("aspect", "plugin", "work"):
        parser.add_argument(name, type=lambda s: Path(s).resolve())
    parser.add_argument("--mpiexec", default="mpiexec")
    parser.add_argument("--ranks", nargs="+", type=int, default=[1, 2])
    parser.add_argument("--inspect", action="store_true")
    args = parser.parse_args()
    if not args.inspect:
        for ranks in args.ranks:
            for profile in ("uniform", "ridge"):
                for route in ("mature", "growing"):
                    run(args, profile, route, ranks)
    from check import verify
    verify(args.work, args.ranks)
