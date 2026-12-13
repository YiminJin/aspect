"""Check the coupled and segregated section constraints on a five-station vertical trace."""
import argparse
import csv
import math
from pathlib import Path

import numpy as np

from check import age_at, section_balance
from check import NEWTON, PICARD, REJECT_FIRST, SAVE, accepted_frame, check_clocks, compare, fault, run, scheme

PLATE_SPEED = 1.e-9
INITIAL_SPEED = .02
SETTINGS = """
subsection Mesh refinement
  set Initial global refinement = 2
end
subsection Material model
  set Model name = prescribed speed probe
end
subsection Postprocess
  set List of postprocessors = moving fault samples, mature fault statistics, accepted section tractions
end
subsection Adiabatic conditions model
  set Model name = function
  subsection Function
    set Function expression = 293;5;1000
  end
end
""" + fault("""set Slip speed prescription = BP3 deep creep
set Deep creep start arclength = .5
set Initial slip rate = .02
set Minimum speed = 1.e-20
set Fault vertices = .5,0; .5,.25; .5,.5; .5,.75; .5,1
set Fit trace to phase = false
set Friction normal stress = adiabatic pressure
set Background compression =
set Record section tractions = true""")


def check_assembly(out, ranks, method):
    points = {}
    for rank in range(ranks):
        shard = {}
        with (out/f"first-load-{rank}.csv").open() as stream:
            for cell, q, y, value in csv.reader(stream):
                # Check imposed rows on every initialization assembly, including
                # line-search trials; retain the first field for the predictor test.
                y, value = float(y), float(value)
                if y > .5 and not math.isclose(value, PLATE_SPEED, rel_tol=0., abs_tol=1.e-21):
                    raise ValueError(f"{out}: deep speed on cell {cell}, q={q} is {value}")
                shard.setdefault((cell, int(q)), (y, value))
        if not shard or points.keys() & shard.keys():
            raise ValueError("Missing or duplicate Stokes cells in the partition")
        points.update(shard)
    if len(points) != 16*9:
        raise ValueError("Incomplete first Stokes assembly")
    y, measured = np.array([points[k] for k in sorted(points)]).T
    if not np.all(np.isfinite(y)) or not np.all(np.isfinite(measured)):
        raise ValueError("Nonfinite first Stokes slip load")
    np.testing.assert_allclose(measured[y>.5], PLATE_SPEED, rtol=0, atol=1.e-21)
    stations = np.linspace(0., 1., 5)
    if method == NEWTON:
        # Newton assembles its starting guess before its first coupled update.
        expected = np.interp(y, stations, [INITIAL_SPEED, INITIAL_SPEED, PLATE_SPEED, PLATE_SPEED, PLATE_SPEED])
        np.testing.assert_allclose(measured, expected, rtol=0, atol=1.e-14)
    else:
        # On this closed predictor Picard first balances the two free
        # station rows. Recover its Q1 rates from the native Q3 load, then
        # integrate traction independently at the section's eight Gauss points.
        hats = np.maximum(0., 1.-4.*np.abs(y[:,None]-stations))
        rates = np.linalg.lstsq(hats, measured, rcond=None)[0]
        np.testing.assert_allclose(hats@rates, measured, rtol=0., atol=1.e-14)
        xi, weights = np.polynomial.legendre.leggauss(8)
        t = .5*(1.+xi)
        balances = np.zeros(3)
        for j in range(2):
            speed = (1.-t)*rates[j]+t*rates[j+1]
            # Positive speed, incoming age 10 s, compression 5 Pa, unit-width
            # vertical section. The midpoint viscosity κ is .5/1.05 Pa s.
            resistance = 5.*.025*np.arcsinh(speed/.002*np.exp((.6+.015*np.log(10.*.001/.008))/.025))+speed
            driving = 3.85-(.5/1.05)*speed
            force = .125*weights*(driving-resistance)
            balances[j] += force@(1.-t)
            balances[j+1] += force@t
        np.testing.assert_allclose(balances[:2], 0., atol=2.e-12, rtol=0.)
    print(out.parent.name, "first Stokes Q3 deep speed min/max (m/s)", measured[y>.5].min(), measured[y>.5].max(),
          "last free element speed range", measured[(y>.25)&(y<.5)].min(), measured[(y>.25)&(y<.5)].max())

    matrix = np.genfromtxt(out/"rate-correction.csv", delimiter=",", names=True)
    if not all(np.isfinite(matrix[name]).all() for name in matrix.dtype.names):
        raise ValueError("Nonfinite section tangent or correction")
    np.testing.assert_array_equal(matrix["id"], np.arange(5))
    np.testing.assert_allclose(matrix["Kd"], matrix["negative_difference"], rtol=1.e-7, atol=2.e-11)
    np.testing.assert_allclose(matrix["recovered"], matrix["target_direction"], rtol=1.e-7, atol=2.e-11)
    np.testing.assert_array_equal(matrix["recovered"][2:], 0.)
    shared = matrix["shared_last_free"][1]
    if not 1.e-4 < shared < matrix["Kd"][1] or matrix["min_points_per_rank"].min() < 1:
        raise ValueError("Unresolved contribution of the shared element or partition")
    if abs(matrix["Kd"][1]-shared-matrix["negative_difference"][1]) < .99*shared:
        raise ValueError("Omitting the shared-element tangent must fail the centered difference")
    print("correction by ID", matrix["recovered"], "max |K d + FD|", max(abs(matrix["Kd"]-matrix["negative_difference"])),
          "shared element contribution (Pa m)", shared, "min Q8 points/rank", matrix["min_points_per_rank"][0])
    return matrix


def check_frames(out, ranks, steps, *, checkpoint=None, log_age=False):
    check_clocks(out, steps)
    parent, slip = np.full(5, 10.), np.zeros(5)
    if checkpoint:
        old, _ = accepted_frame(checkpoint, steps[0]-1, 1)
        parent, slip = [np.array([float(old[j][key]) for j in range(5)]) for key in ("Theta_s", "slip")]
    for step in steps:
        labels, _ = accepted_frame(out, step, ranks)
        rates, ages, slips = [np.array([float(labels[j][key]) for j in range(5)])
                              for key in ("V_m_s", "Theta_s", "slip")]
        np.testing.assert_array_equal(rates[2:], PLATE_SPEED)
        dt = .0125 if step else 0.
        np.testing.assert_allclose(ages, age_at(parent, rates, dt), rtol=1e-15, atol=0.)
        np.testing.assert_allclose(slips, slip+rates*dt, rtol=1e-15, atol=0.)
        if step and not (out/f"tangent-{step}.csv").exists():
            raise ValueError("Missing positive-duration rate actions")
        force, scale = section_balance(out, ranks, step, labels, parent, log_age)
        relative = force/scale
        if max(abs(relative[:2])) > 1.01e-12 or min(relative[2:]) < .01:
            raise ValueError(f"{out} free balance or signed imposed reaction: {relative}")
        print(out.parent.name, step, "max relative free balance", max(abs(relative[:2])),
              "deep reactions (Pa m)", force[2:])
        parent, slip = ages, slips


def compare_outputs(a, b, step, ranks=1, exact=False):
    compare(a, b, step, ranks, exact=exact)
    load = lambda out: np.genfromtxt(out/f"tractions-{step}.csv", delimiter=",", names=True)
    old, new = load(a), load(b)
    np.testing.assert_array_equal(old["id"], new["id"])
    for name in ("raw_Pa", "filtered_Pa", "shear_Pa"):
        if not np.isfinite(old[name]).all() or not np.isfinite(new[name]).all():
            raise ValueError(f"Nonfinite {name} at step {step}")
        np.testing.assert_allclose(old[name], new[name], rtol=0 if exact else 1e-8, atol=0 if exact else 1e-10)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("prefix", "probe", "bp3", "layered", "retry", "destination"):
        parser.add_argument(name, type=lambda p: Path(p).resolve())
    parser.add_argument("--mpiexec", default="mpiexec")
    args = parser.parse_args()
    args.destination.mkdir(parents=True, exist_ok=False)
    common = dict(prefix=args.prefix, root=args.destination, mpiexec=args.mpiexec)
    base = args.prefix/"benchmarks/fixed_fault/fixed_fault.prm"
    plugins = [args.probe, args.bp3, args.layered]
    def case(name, method, extra="", libraries=plugins, **kwargs):
        return run(name, base, libraries, settings=SETTINGS+scheme(method)+extra, **kwargs, **common)

    serial = case("newton", NEWTON, SAVE)
    check_frames(serial, 1, [0,1,2])
    reference = check_assembly(serial, 1, NEWTON)
    for method, name, ranks in ((NEWTON, "newton-two", 2), (PICARD, "picard", 1)):
        out = case(name, method, ranks=ranks)
        check_frames(out, ranks, [0,1,2])
        observed = check_assembly(out, ranks, method)
        for column in ("Kd", "recovered", "shared_last_free"):
            np.testing.assert_allclose(observed[column], reference[column], rtol=1e-8, atol=2e-11)
        for step in range(3):
            compare_outputs(serial, out, step, ranks)

    # The speed prescription and resistance law are independent selections.
    vertices = args.destination/"vertices.txt"
    # BP3 requires a 60 degree trace. Keep both contacts away from box corners.
    vertices.write_text("id x_m y_m initial_age_s\n"+"".join(
        f"{i} {i/4/math.sqrt(3)} {1-i/4} 10\n" for i in range(5)))
    logarithmic = case("log-age", NEWTON, fault(f"""set Fault vertices =
set Fault geometry = boundary spanning
set Fault vertex file = {vertices}
set Resistance law = BP3 depth dependent RSF""")+"""
subsection Geometry model
  subsection Box
    set Box origin X coordinate = -.25
  end
end
""")
    check_frames(logarithmic, 1, [0,1,2], log_age=True)

    restarted = case("continued", NEWTON, checkpoint=serial)
    check_frames(restarted, 1, [2], checkpoint=serial)
    compare_outputs(serial, restarted, 2, exact=True)
    retried = case("retried", NEWTON, REJECT_FIRST, [*plugins,args.retry])
    if (retried.parent/"log").read_text().count("Repeating the current time step") != 1:
        raise ValueError("Expected a rejected 25 ms physical interval")
    check_frames(retried, 1, [0,1,2])
    for step in range(3):
        compare_outputs(serial, retried, step, exact=True)


if __name__ == "__main__":
    main()
