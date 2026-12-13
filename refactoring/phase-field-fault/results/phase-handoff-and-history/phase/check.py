"""Mature interior phase at returned Picard, recovery and acceptance. SI units."""
import argparse
from pathlib import Path
import subprocess

import numpy as np


def run(sdk, root, name, ranks=1, first=False, duration=.08, retry=False, geometry="advected interior", static=False):
    case = root / name
    case.mkdir(parents=True)
    phase = "0.30+0.05*x+0.04*y"
    method = "explicit DG SSPRK3"

    def order(triple, scalar):
        return ", ".join(([scalar] + triple) if first else (triple + [scalar]))

    def expression(value):
        return order(["0"]*3, value).replace(", ", ";")

    library = sdk / "phase/libphase_handoff.release.so"
    layered = sdk / "ctest/liblayered_moving_fault.release.so"
    prm = case / "case.prm"
    prm.write_text(f"""include $ASPECT_SOURCE_DIR/benchmarks/layered_moving_fault/layered.prm
set Additional shared libraries = {library}, {layered}
set Output directory = {case}/output
set End time = 0.08
subsection Geometry model
  subsection Box
    set X extent = 3
    set Y extent = 1
    set Box origin X coordinate = 0
    set Box origin Y coordinate = 0
  end
end
subsection Mesh refinement
  set Initial global refinement = 0
end
subsection Time stepping
  set List of model names = {"shorter phase retry" if retry else "function"}
  subsection Function
    set Function expression = {duration}
  end
end
subsection Compositional fields
  set Names of fields = {order(["stress_xx","stress_yy","stress_xy"],"phase_field")}
  set Types of fields = {order(["stress"]*3,"phase field")}
  set Compositional field methods = {order([method]*3,"static" if static else method)}
end
subsection Initial composition model
  subsection Function
    set Function expression = {expression(phase)}
  end
end
subsection Boundary velocity model
  set Prescribed velocity boundary indicators = left:function, right:function, bottom:function
  subsection Function
    set Function expression = 1;0
  end
end
subsection Boundary traction model
  set Prescribed traction boundary indicators = top:function
  subsection Function
    set Function expression = 0;0
  end
end
subsection Boundary composition model
  set List of model names = function
  subsection Function
    set Function expression = {expression(phase+"+0.5*t")}
  end
end
subsection Material model
  set Model name = phase handoff
  subsection Phase field fault
    set Fault vertex file =
    set Fault vertices = 0.09,0.5; 0.86,0.5
    set Fault geometry = {geometry}
    set Normal integral subdivisions = 1
    set Profile half width = 0
    set Radiation damping = 1e8
  end
end
subsection Postprocess
  set List of postprocessors = composition statistics
end
""")
    command = (["mpiexec", "-np", str(ranks)] if ranks > 1 else []) + [sdk / "aspect-release", prm]
    with (case / "log").open("w") as log:
        subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True, timeout=90)
    return case

# Unit-width Q2 Bernstein cells, with y-independent x advection. Integrating
# the test derivative and upwind faces against the trial basis gives M^-1 L.
def advance(c, t, dt):
    def derivative(values, time):
        flux = np.r_[.30 + .50*time, values[:-1, 2]]
        action = np.array([[-7., -2., 0.], [10., 0., -1.], [-3., 2., -2.]])
        return values @ action.T + flux[:, None]*[9., -9., 3.]

    first = c + dt*derivative(c, t)
    second = .75*c + .25*(first + dt*derivative(first, t+dt))
    return c/3 + 2/3*(second + dt*derivative(second, t+dt/2))


def analytic_control():
    initial = np.full((2, 3), [[.3], [.4]])
    half = advance(initial, 0., .04)
    for values, mean, trace in [(half, .3962016, .3675936),
                                (advance(initial, 0., .08), .3926528, .3423488),
                                (advance(half, .04, .04), .3926716788736, .3419868246016)]:
        np.testing.assert_allclose([values[1].mean(), values[1, 0]], [mean, trace], rtol=0, atol=5e-15)


def gauss(n):
    x, w = np.polynomial.legendre.leggauss(n)
    return (1+x)/2, w/2


def evaluate(c, x, y):
    cell = x.astype(int)
    u = x-cell
    return (1-u)**2*c[cell, 0] + 2*u*(1-u)*c[cell, 1] + u**2*c[cell, 2] + .04*y


def compliance(d):
    return 50*d*(1+d)/(1-d)**2


def profile(c, ends):
    # Full vertical rays and one three-station panel along the horizontal
    # segment. Integrate in y at higher order and invert the Q1 mass directly.
    s, weights = gauss(3)
    y, normal_weights = gauss(24)
    x = ends[0] + (ends[1]-ends[0])*s
    rays = compliance(evaluate(c, x[:, None], y)) @ normal_weights
    return np.linalg.solve(np.array([[2., 1.], [1., 2.]])/6,
                           np.array([1-s, s]) @ (weights*rays))


def slip_density(c, ends, x, y, rates):
    u = (x-ends[0])/(ends[1]-ends[0])
    interpolation = np.array([1-u, u])
    chi = compliance(evaluate(c, x, y))/(profile(c, ends) @ interpolation)
    return np.where((u>=0) & (u<=1), chi*(rates @ interpolation), 0.)


# One row per physical point on each rank. All three unit squares use Q3.
columns = ("step dt x y phase parent vx vy gamma shear chi " +
           " ".join(f"{key}{i}" for i in range(2) for key in
                    "xm ym integral xold yold memory slip age speed completed".split())).split()


def records(case):
    events = {}
    for path in (case/"output").glob("phase-*.txt"):
        for line in path.read_text().splitlines():
            event, *row = line.split()
            key = (event, int(row[0]), float(row[1]))
            events.setdefault(key, []).append(tuple(map(float, row)))
    for key, rows in events.items():
        assert len(rows) == 27, (key, len(rows))
        events[key] = np.sort(np.array(rows, dtype=[(k, float) for k in columns]), order=["x", "y"])
    return events


def error(actual, expected, tolerance):
    value = np.max(abs(actual-expected))
    assert value <= tolerance, (value, tolerance, actual, expected)
    return value


def pair(row, name):
    return np.array([row[name+str(i)] for i in range(2)])


def check(case, moving=True, static=False):
    events = records(case)
    c = .30 + .05*(np.arange(3)[:, None] + np.array([0., .5, 1.]))
    origin = np.array([.09, .86])
    maxima = np.zeros(5)
    time = 0.
    for key in sorted(events, key=lambda k: (k[1], k[0]=="accepted", -k[2])):
        event, step, dt = key
        data = events[key]
        x, y = data["x"], data["y"]
        accepted = event == "accepted"
        leg = dt if accepted else dt/2
        values = c if static else advance(c, time, leg)
        ends = origin + (time+leg if moving else 0.)
        # Slip perturbs the accepted 1 m/s velocity slightly. Bound its effect
        # separately from the SSPRK choice and the normal integral in metres.
        velocity = max(error(data["vx"], 1., 1e-8), error(data["vy"], 0., 1e-8))
        phase = error(data["phase"], evaluate(values, x, y), 2e-9)
        if step:
            error(data["parent"], evaluate(c, x, y), 2e-9)
        row = data[0]
        trace = error(pair(row, "xm"), ends, 2e-9)
        error(pair(row, "ym"), .5, 2e-9)
        integral = error(pair(row, "integral"), profile(values, ends), 2e-6)
        weight = error(data["chi"], slip_density(values, ends, x, y, np.ones(2)), 5e-8)
        maxima = np.maximum(maxima, [velocity, phase, trace, integral, weight])
        if event == "recovered" and step == 1:
            # At zero initial stress, the mean of the recovered DG polynomial
            # equals twice the Q8 mean of the shear response, up to the tiny
            # end rotation. Q3 integrates the FE velocity gradient exactly.
            q, w = gauss(8)
            shape = np.outer(w, w).ravel()
            x8, y8 = np.tile(q, 8), np.repeat(q, 8)
            w3 = np.outer(gauss(3)[1], gauss(3)[1]).ravel()
            cell = data[data["x"] < 1.]
            shear = w3 @ cell["shear"]
            def expected(field):
                slip = slip_density(field, ends, x8, y8, pair(row, "completed"))
                return 10*dt/(1+dt/2)*(w3 @ cell["gamma"] - shape @ slip)
            defect = error(shear, expected(values), 2e-15)
            print(case.name, dt, "recovered shear Pa, error", shear, defect)
            if not static:
                full = advance(c, time, dt)
                split = advance(values, time+dt/2, dt/2)
                gaps = [abs(shear-expected(full)), np.max(abs(evaluate(values, x, y)-evaluate(full, x, y))),
                        np.max(abs(evaluate(split, x, y)-evaluate(full, x, y)))]
                print("wrong mechanics Pa, midpoint and split publication errors", *gaps)
                assert np.all(np.array(gaps) > [2e-15, 2e-9, 2e-9])
        if accepted:
            time += dt
            c = values
    assert abs(time-.08) < 1e-14 and ("accepted", 0, 0.) in events
    print(case.name, "max velocity, phase, trace, integral, chi", maxima)
    return events


def compare_retry(clean, retried):
    assert clean.keys() | {("returned", 1, .08), ("recovered", 1, .08)} == retried.keys()
    for key in clean:
        for name in columns:
            np.testing.assert_array_equal(clean[key][name], retried[key][name], err_msg=str((key, name)))
    # The discarded attempt saw the same accepted label state as its retry.
    for name in ("xold", "yold", "memory", "slip", "age", "speed"):
        for vertex in ("0", "1"):
            np.testing.assert_array_equal(retried["recovered", 1, .08][name+vertex],
                                          retried["recovered", 1, .04][name+vertex])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sdk", type=Path)
    parser.add_argument("root", type=Path)
    parser.add_argument("--baseline", type=Path)
    args = parser.parse_args()
    analytic_control()
    def solve(name, ranks, **settings):
        case = run(args.sdk.resolve(), args.root.resolve(), name, ranks, **settings)
        events = check(case, settings.get("geometry") != "fixed interior",
                       settings.get("static", False))
        if args.baseline:
            reference = records(args.baseline / name)
            assert reference.keys() == events.keys()
            for key in events:
                np.testing.assert_array_equal(events[key], reference[key])
        return events

    for ranks in (1, 2):
        for first in (True, False):
            name = f'{"first" if first else "last"}-{ranks}'
            full = solve(name, ranks, first=first)
            assert ("returned", 1, .08) in full and ("recovered", 1, .08) in full
            clean = solve(name+"-clean", ranks, first=first, duration=.04)
            retry = solve(name+"-retry", ranks, first=first, retry=True)
            compare_retry(clean, retry)
        solve(f"fixed-{ranks}", ranks, geometry="fixed interior")
        solve(f"static-{ranks}", ranks, geometry="fixed interior", static=True)


if __name__ == "__main__":
    main()
