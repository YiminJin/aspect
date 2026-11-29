#!/usr/bin/env python3
"""Run a pair of ordinary solver entries with identical physical initial data."""
import argparse
from pathlib import Path
import os
import shutil
import subprocess

HERE = Path(__file__).resolve().parent
CASES = {
    # A constant phase is representable at every quadrature point on both paths.
    "uniform": (".2", ".01*(y-.5);0", 8),
    # Scaled compact AT1 profile. The support endpoints and the cusp are mesh faces.
    "ridge": (".2*max(0,1-abs(y-.5)/.25)^2",
              "(.01+.04*(x-.5))*(y-.5);-.02*(y-.5)^2", 8),
    # Equal in-plane normals do not drive slip; the intact rock is prestressed.
    "relax": (".2*max(0,1-abs(y-.5)/.25)^2", ".01;0", 0)
}


def run_pair(aspect, plugin, destination, case, nx, ny, dt, end, growing_solver="auto",
             *, specimen=None, normal_stress=4, common_settings="", route_settings=None):
    phase, wall, shear = CASES[case] if specimen is None else specimen
    # Match the simulator's repeated addition. For example, eight steps of
    # 0.00625 s end one ulp below the literal 0.05; a ninth, 7e-18 s attempt
    # would measure a different interval.
    steps = round(end / dt)
    if abs(steps * dt - end) > 1e-13 * end:
        raise ValueError("Supply a whole number of fixed duration steps")
    end = 0.
    for _ in range(steps):
        end += dt
    destination.mkdir(parents=True)
    env = dict(os.environ, OMP_NUM_THREADS="1", DEAL_II_NUM_THREADS="1",
               OPENBLAS_NUM_THREADS="1")
    for route, observer in (("mature", "mature fault statistics"),
                            ("growing", "phase field fault history")):
        output = destination / route
        output.mkdir()
        if route == "growing":
            shutil.copyfile(destination / "mature" / "initial-velocity.txt",
                            output / "initial-velocity.txt")
        prm = destination / (route + ".prm")
        stress = f"{normal_stress},{normal_stress},{shear}"
        initial_stress = (f"set Initial deviatoric stress = {stress}"
                          if route == "growing" else "")
        prm.write_text((HERE / "common.prm").read_text()
                       + (HERE / (route + ".prm")).read_text() + f"""
set End time = {end}
set Maximum first time step = {dt}
set Maximum time step = {dt}
set Additional shared libraries = {plugin}
set Output directory = {output}
subsection Solver parameters
 set Growing fault linear solver = {growing_solver}
end
subsection Geometry model
 subsection Box
  set X repetitions = {nx}
  set Y repetitions = {ny}
 end
end
subsection Boundary velocity model
 subsection Function
  set Function expression = {wall}
 end
end
subsection Initial composition model
 subsection Function
  set Function expression = {stress.replace(',', ';')};{phase}
 end
end
subsection Material model
 subsection Phase field fault
  {initial_stress}
  subsection Exterior parent stress
   set Function expression = {stress.replace(',', ';')}
  end
 end
end
subsection Postprocess
 set List of postprocessors = {observer}, formed reduction
end
""" + common_settings + (route_settings or {}).get(route, ""))
        with (destination / (route + ".log")).open("w") as log:
            subprocess.run([aspect, prm], stdout=log, stderr=subprocess.STDOUT,
                           env=env, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("aspect", "plugin", "destination"):
        parser.add_argument(name, type=lambda p: Path(p).resolve())
    parser.add_argument("--case", choices=CASES, default="uniform")
    parser.add_argument("--mesh", type=int, nargs=2, default=(4, 4))
    parser.add_argument("--dt", type=float, default=.025)
    parser.add_argument("--end", type=float, default=.05)
    parser.add_argument("--suite", action="store_true")
    parser.add_argument("--ridge-solver", choices=("auto", "direct"), default="auto",
                        help="Growing solver for compact-ridge space refinement")
    args = parser.parse_args()
    if not args.suite:
        run_pair(args.aspect, args.plugin, args.destination, args.case, *args.mesh,
                 args.dt, args.end, args.ridge_solver if args.case == "ridge" else "auto")
        return
    # Time refinement keeps the final physical clock fixed. Space refinement
    # keeps dt and the fault discretizations (four strips, five vertices) fixed.
    for divisor in (1, 2, 4, 8):
        run_pair(args.aspect, args.plugin, args.destination / f"uniform-{divisor}",
                 "uniform", 4, 4, .025/divisor, .05)
    for n in (4, 8, 16):
        run_pair(args.aspect, args.plugin, args.destination / f"ridge-{n}",
                 "ridge", n, n, .0125, .025, args.ridge_solver)
    for divisor in (1, 2, 4):
        dt = .05 / divisor
        run_pair(args.aspect, args.plugin, args.destination / f"relax-{divisor}",
                 "relax", 4, 4, dt, dt)


if __name__ == "__main__":
    main()
