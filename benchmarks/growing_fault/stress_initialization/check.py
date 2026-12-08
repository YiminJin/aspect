#!/usr/bin/env python3
"""Check reordered polynomial stress initialization at the actual mechanics inputs."""
import argparse
import csv
import math
import os
from pathlib import Path
import subprocess

HERE = Path(__file__).resolve().parent
CASES = HERE.parent / "formed_reduction"
ENV = dict(os.environ, OMP_NUM_THREADS="1", DEAL_II_NUM_THREADS="1",
           OPENBLAS_NUM_THREADS="1")
G = 100.0
VISCOSITY = 20.0
INITIALIZATION_INTERVAL = 1e-5
TOLERANCE = 2e-12  # Pa, absolute error of interpolation and the mature mass projection


def tensor(x, y, coarse):
    xx = -4 + x*(3/10) + y*(2/5 + y/2)
    # The right-half quadratic has nodal values (0, 0, 0.1) on the
    # coarse Q2 cell. After startup refinement its two pieces are exact.
    right_half = x*(x - 0.5)/5 if coarse else (2/5) * max(x - 0.5, 0)**2
    yy = 2 + x*(1/5 + x/4) - 7*y/10 + right_half
    return xx, yy, 8 + (7*x - 3*y)/10, -(xx + yy)


def check_samples(path, columns, cells, points, factor=1.0):
    keys = set()
    worst = [0.0] * len(columns)
    with path.open() as stream:
        for row in csv.DictReader(stream):
            key = (row["cell"], int(row["q"]))
            if key in keys:
                raise AssertionError(f"{path}: duplicate cell and point {key}")
            keys.add(key)
            expected = tensor(float(row["x"]), float(row["y"]), coarse=(cells == 1))
            for i, name in enumerate(columns):
                value = float(row[name])
                error = abs(value - factor * expected[i])
                if not math.isfinite(error) or error > TOLERANCE:
                    raise AssertionError(f"{path} {key} {name}: {value} vs {factor * expected[i]} Pa")
                worst[i] = max(worst[i], error)
            for name in ("cohesive_norm", "Axx", "Ayy", "Azz", "Axy"):
                if row.get(name) and float(row[name]) != 0.0:
                    raise AssertionError(f"Initial stress set cohesive strain at {key}: {row[name]}")
    number_of_cells = len({cell for cell, q in keys})
    if len(keys) != points or number_of_cells != cells:
        raise AssertionError(f"{path}: found {len(keys)} points on {number_of_cells} cells, "
                             f"expected {points} on {cells}")
    print(f"{path.name}: {len(keys)} points, {number_of_cells} cells, max "
          + ", ".join(f"{name} {error:.3g}" for name, error in zip(columns, worst)) + " Pa")


def run(aspect, prm, log, error=None):
    with log.open("w") as stream:
        result = subprocess.run([aspect, prm], cwd=prm.parent, env=ENV,
                                stdout=stream, stderr=subprocess.STDOUT)
    if error:
        if result.returncode == 0 or error not in log.read_text():
            raise AssertionError(f"Expected '{error}' in {log}")
        print(f"{prm.name}: rejected with '{error}'")
    elif result.returncode:
        raise RuntimeError(f"ASPECT exited {result.returncode}; see {log}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("aspect", "plugin", "destination"):
        parser.add_argument(name, type=lambda s: Path(s).resolve())
    args = parser.parse_args()
    args.destination.mkdir(parents=True, exist_ok=False)
    for route in ("mature", "growing"):
        directory = args.destination / route
        directory.mkdir()
        phase_method = "static" if route == "mature" else "midpoint fault phase"
        refinement = "set Initial global refinement = 1" if route == "mature" else """
 set Initial adaptive refinement = 1
 set Strategy = minimum refinement function
 set Coarsening fraction = 0
 subsection Minimum refinement function
  set Function expression = 1
 end"""
        prm = directory / "initial.prm"
        output = directory / "out"
        observer = "mature fault statistics" if route == "mature" else "phase field fault history"
        prm.write_text((CASES / "common.prm").read_text() + (CASES / f"{route}.prm").read_text() + f"""
set End time = 0.001
set Maximum time step = 0.001
set Maximum first time step = 0.001
set Additional shared libraries = {args.plugin}
set Output directory = {output}
subsection Mesh refinement
 {refinement}
end
subsection Compositional fields
 set Names of fields = phase_field, stress_yy, stress_xy, stress_xx
 set Types of fields = phase field, stress, stress, stress
 set Compositional field methods = {phase_method}, explicit DG SSPRK3, explicit DG SSPRK3, explicit DG SSPRK3
end
subsection Initial composition model
 set List of model names = polynomial fault stress
end
subsection Boundary velocity model
 subsection Function
  set Function expression = 0;0
 end
end
subsection Boundary composition model
 set Fixed composition boundary indicators =
end
subsection Postprocess
 set List of postprocessors = {observer}, initial fault stress samples
end
""")
        run(args.aspect, prm, directory / "run.log")
        if route == "mature":
            # The initialization Stokes solve relaxes its stress parent over the
            # configured fictive Maxwell interval. Its physical timestep is zero.
            retention = 1. / (1. + .5*G*INITIALIZATION_INTERVAL/VISCOSITY)
            check_samples(output / "parent-0-4-r0.csv", ("xx", "yy", "xy"), 4, 36, retention)
        else:
            # Each cell/strip intersection has a 6 x 6 native rule. The
            # horizontal split doubles the four coarse intersections.
            for tag, cells, points in (("0-1", 1, 144), ("0-4", 4, 288), ("1-4", 4, 288)):
                check_samples(output / f"parent-{tag}-r0.csv", ("xx", "yy", "xy", "zz"), cells, points)
            check_samples(output / "points-0000-r0.csv", ("tauxx", "tauyy", "tauxy", "tauzz"), 4, 288)
            if not (output / "points-0001-r0.csv").is_file():
                raise AssertionError("The growing case did not publish its first physical step")

            # An ordinary observer can read the first coarse mesh before any
            # mechanics solve, including when the solver is skipped on that pass.
            skipped = directory / "skip-coarse-solver.prm"
            skipped_output = directory / "skip-coarse-solver"
            skipped.write_text(f"""include {prm}
set Output directory = {skipped_output}
subsection Mesh refinement
 set Skip solvers on initial refinement = true
 set Run postprocessors on initial refinement = true
end
""")
            run(args.aspect, skipped, directory / "skip-coarse-solver.log")
            check_samples(skipped_output / "initial-output-0-1-r0.csv", ("xx", "yy", "xy", "zz"), 1, 144)
            check_samples(skipped_output / "parent-1-4-r0.csv", ("xx", "yy", "xy", "zz"), 4, 288)

            # The supplied components are finite but their plane-strain zz
            # overflows. No constitutive evaluation should see that tensor.
            invalid = directory / "nonfinite-zz.prm"
            invalid.write_text(f"""include {prm}
set Output directory = {directory / "nonfinite-zz"}
subsection Initial composition model
 set List of model names = function
 subsection Function
  set Function expression = .2;1e308;0;1e308
 end
end
""")
            run(args.aspect, invalid, directory / "nonfinite-zz.log", error="finite native stress")


if __name__ == "__main__":
    main()
