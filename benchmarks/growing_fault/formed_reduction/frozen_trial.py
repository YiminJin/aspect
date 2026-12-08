"""Generate and run the fixed-fault comparison using the ordinary ASPECT entry points."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import time

HERE = Path(__file__).resolve().parent


def run(args, name, route, *, ranks=1, prescribed=False, fixed=True, dt=.025,
        steps=3, switch=.05, nx=4, observe=True, adaptive=False, save=False, resume=None):
    dest = args.work / name
    dest.mkdir(parents=True)
    output = dest / "output"
    restart = ""
    if resume:
        shutil.copytree(args.work / resume / "output/restart/02", output / "restart/02")
        restart = "set Resume computation = true\nsubsection Checkpointing\n set Resume checkpoint = 2\nend"
    if save:
        restart += "\nsubsection Checkpointing\n set Steps between checkpoint = 1\n set Number of checkpoints to keep = 4\nend"
    material = ("set Fix cohesive phase = " + str(fixed).lower() if route == "growing" else
                "set Minimum speed = 1e-30\nset Background compression =")
    if prescribed and route == "mature":
        material += "\n set Slip speed prescription = patch kinematics"
    # Match the simulator's serial additions. A compensated sum can leave
    # one extra sub-ulp timestep at a nominally identical end time.
    horizon = 0.
    for _ in range(steps):
        horizon += dt
    # The prescribed control measures reaction at zero bulk strain rate.
    wall = "0;0" if prescribed else f"if(t>{switch},.12*(y-.5),0);if(t>{switch},.12*(x-.5),0)"
    prm = dest / "case.prm"
    prm.write_text(f"""include {HERE}/common.prm
include {HERE}/{route}.prm
set Output directory = {output}
set Additional shared libraries = {args.plugin}, {args.dashpot_plugin}
set End time = {horizon}
set Maximum first time step = {dt/4 if adaptive else dt}
set Maximum time step = {dt}
set Maximum relative increase in time step = 100
set Timing output frequency = 1
set Nonlinear solver failure strategy = {'cut timestep size' if adaptive else 'abort program'}
subsection Geometry model
 subsection Box
  set X repetitions = {nx}
  set Y repetitions = {nx}
 end
end
subsection Material model
 set Model name = {'uniform fault trial' if observe else 'phase field fault'}
 subsection Phase field fault
  {material}
  set Resistance law = {'patch kinematics' if prescribed else 'linear dashpot'}
  set Dashpot impedance = 20
  set Patch speed = .04
 end
end
subsection Solver parameters
 set Growing fault linear solver = direct
end
subsection Initial composition model
 subsection Function
  set Function expression = y;y;2;.2
 end
end
subsection Boundary composition model
 subsection Function
  set Function expression = y;y;2;.2
 end
end
subsection Boundary velocity model
 subsection Function
  set Function expression = {wall}
 end
end
{restart}
"""+("" if observe else "subsection Postprocess\n set List of postprocessors = velocity statistics\nend\n"))
    if observe and route == "mature":
        with prm.open("a") as stream:
            stream.write("subsection Postprocess\n set List of postprocessors = mature fault statistics, uniform fault fields\nend\n")
    env = os.environ | dict.fromkeys(("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                                      "DEAL_II_NUM_THREADS"), "1")
    start = time.monotonic()
    with (dest / "log").open("w") as log:
        result = subprocess.run([args.mpiexec, "-np", str(ranks), args.aspect, prm],
                                stdout=log, stderr=subprocess.STDOUT, env=env)
    (dest / "runtime.json").write_text(json.dumps(time.monotonic()-start))
    if result.returncode:
        raise RuntimeError(dest / "log")
    statistics = [line.split() for line in (output/"statistics").read_text().splitlines()
                  if line.strip() and not line.startswith("#")]
    if int(statistics[-1][0]) != (5 if adaptive else steps) or abs(float(statistics[-1][1])-horizon)>1e-13:
        raise ValueError(f"Unexpected accepted clock in {output}")
    print(name, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("aspect", "plugin", "dashpot_plugin", "work"):
        parser.add_argument(key, type=lambda value: Path(value).resolve())
    parser.add_argument("--mpiexec", default="mpiexec")
    parser.add_argument("--suite", choices=("check", "timing"), default="check")
    args = parser.parse_args()
    if args.suite == "timing":
        variants = [("fixed", "growing", True), ("natural", "growing", False), ("trace", "mature", False)]
        for pair in range(5):
            for label, route, fixed in (variants if pair%2==0 else reversed(variants)):
                run(args, f"time-{pair}-{label}", route, fixed=fixed, observe=False, steps=12, switch=.28, nx=8)
        return
    for n in (1, 2):
        for prescribed in (True, False):
            label = "imposed" if prescribed else "free"
            for route in ("growing", "mature"):
                run(args, f"{label}-{route}-{n}", route, ranks=n, prescribed=prescribed)
    run(args, "natural", "growing", fixed=False)
    for label, fixed in (("fixed", True), ("natural", False)):
        run(args, "resolved-"+label, "growing", fixed=fixed, nx=8, steps=12, switch=.28)
    run(args, "seed", "growing", prescribed=True, steps=1, save=True, ranks=2)
    run(args, "resume", "growing", prescribed=True, resume="seed", ranks=2)
    for route in ("growing", "mature"):
        for factor in (1, 2):
            run(args, f"refine-{route}-{factor}", route, dt=.025/factor, steps=3*factor, switch=1.)
        run(args, f"adaptive-{route}", route, adaptive=True, switch=.05)


if __name__ == "__main__":
    main()
