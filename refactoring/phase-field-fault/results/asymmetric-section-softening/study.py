"""Stage 17B. Run the continuous and displacement calculations on common clocks."""
from pathlib import Path
import sys

from problem import balance, errors, mean_x, samples, start, weights, write
from diagnostics import (numerical_probe, passive_errors, projection, reference_probe,
                         straight_limit, translation)
from displacement import Mesh, solve
from reference import Reference


def check_history(rows):
    for a, b in zip(rows, rows[1:]):
        assert b["V_m_s"] > 0 and b["f_Pa"] > 0 and b["age_s"] > 0
        assert b["travel_m"] > a["travel_m"] and b["U_m"] > a["U_m"]
        assert abs((b["travel_m"]-a["travel_m"])-(b["U_m"]-a["U_m"])) < 1.e-18
        assert b["friction_J_m2"] > a["friction_J_m2"]
        assert b["exchange_J_m2"] >= a["exchange_J_m2"]


def check_section_difference(change):
    """Tolerances for matched histories, excluding the independently measured centroid."""
    assert max(change[k] for k in ("U_m", "travel_m")) < 1.e-17
    assert change["V_m_s"] < 1.e-13 and change["age_s"] < 1.e-11
    assert change["C_m_Pa"] < 1.e-25
    assert max(change[k] for k in ("T_Pa", "f_Pa", "torque_N")) < 1.e-4
    assert max(v for k, v in change.items() if k.endswith("J_m2")) < 1.e-8


def check_displacement(run, measure, path, n, steps, error):
    check_history(run.history)
    checks = run.checks
    assert checks["strain"] < .005 and checks["max_step_Dc"] < .001
    assert checks["weak_Pa"] < 1.e-5 and checks["residual_m"] < 1.e-15
    assert checks["slip_error_m"] < 1.e-15 and checks["transfer_J_m2"] < 1.e-9
    assert checks["endpoint_J_m2"] < 1.e-9
    if path == "fixed":
        assert checks["max_balance_J_m2"] < 1.e-9
    else:
        assert checks["omitted_J_m2"] < -.1
    if n >= 27 and steps == 256:
        assert checks["max_balance_J_m2"] < 5.e-6
        if measure == "rotation":
            assert checks["exchange_error_W_m2"] < 1.e-5
        assert max(error["U_m"], error["travel_m"]) < 2.e-15
        assert error["V_m_s"] < 1.e-12 and error["age_s"] < 2.e-10
        assert error["torque_N"] < .001 and error["f_Pa"] < .01
        assert max(v for k, v in error.items() if k.endswith("J_m2")) < 5.e-6
        assert error["centroid_m"] < 1.e-16


def study(folder):
    assert abs(mean_x+.04296654) < 5.e-9
    projection(folder)
    translation()
    histories, moments, comparisons, checks, pairs = [], [], [], [], []
    probes, profiles, charts = [], [], []
    for measure in weights:
        rotation = measure == "rotation"
        parent = start(measure)
        native = start(measure, "discrete")
        matched = {}
        for path in (("fixed", "asymmetric", "uniform") if rotation else ("asymmetric", "uniform")):
            case = dict(measure=measure, path=path)
            ref = Reference(parent, measure, path)
            target = ref.history()
            check_history(target)
            assert max(map(abs, balance(target))) < 1.e-9
            for i, row in enumerate(target):
                histories.append(dict(**case, method="continuous", **row))
                if i in (0, samples//2, samples):
                    c, cross, spring = ref.moments(i/samples)
                    moments.append(dict(**case, t_s=row["t_s"], C_m_Pa=c, Cx_m_Pa=cross, Ck_m_Pa=spring))
            change = errors(target, Reference(parent, measure, path, tight=False).history())
            check_section_difference(change)
            comparisons.append(dict(**case, comparison="tolerance", cells_per_w=0, steps=0, **change))
            if rotation:
                probe = reference_probe(path, ref)
                probes.append(probe)
                if path == "asymmetric":
                    straight_limit(folder, target[samples//2])

            def match(rows, n, steps):
                if path == "asymmetric":
                    matched[n, steps] = rows
                elif path == "uniform":
                    diff = errors(matched[n, steps], rows)
                    assert diff["C_m_Pa"] < 1.e-25 and diff["centroid_m"] > 6.e-5
                    if rotation and n in (0, 27, 32):
                        check_section_difference(diff)
                    if not rotation:
                        assert diff["V_m_s"] > 5.e-6 and diff["exchange_J_m2"] > .1
                    pairs.append(dict(measure=measure, cells_per_w=n, steps=steps, **diff))

            match(target, 0, 0)
            # Hold the continuum parent fixed for refinement. Separately replay
            # the numerical parent on the original 32 cells per w and Gauss 8.
            grids = [(3, 256), (9, 256)] if rotation else []
            counts = (16, 32, 64, 128, 256) if rotation else (64, 256)
            grids.extend((27, steps) for steps in counts)
            previous = None
            for n, steps in grids:
                grid = dict(**case, cells_per_w=n, steps=steps)
                mesh = Mesh(n, measure)
                run = solve(mesh, parent, path, steps)
                diff = errors(run.history, target)
                check_displacement(run, measure, path, n, steps, diff)
                match(run.history, n, steps)
                comparisons.append(dict(**grid, comparison="displacement", **diff))
                checks.append(dict(**grid, start="cycle", moving=False, **run.checks))
                if rotation:
                    probes.append(numerical_probe(path, run, n, steps, ref, probe, profiles))
                if n == 27 and path != "fixed":
                    if previous:
                        factor = (steps/previous["steps"])**2
                        for key in ("U_m", "travel_m", "age_s", "friction_J_m2", "exchange_J_m2", "budget"):
                            current = run.checks["max_balance_J_m2"] if key == "budget" else diff[key]
                            assert .9 < previous[key]/current/factor < 1.1, (path, steps, key)
                    previous = dict(**diff, steps=steps, budget=run.checks["max_balance_J_m2"])
                if n == 27 and steps == 256:
                    histories.extend(dict(**case, method="displacement", **row) for row in run.history)
                    if rotation and path != "uniform":
                        shifted = solve(mesh, parent, path, steps, moving=True)
                        check_displacement(shifted, measure, path, n, steps, errors(shifted.history, target))
                        diff = errors(run.history, shifted.history)
                        check_section_difference(diff)
                        assert diff["centroid_m"] < 1.e-16
                        charts.append(dict(**grid, **diff, **passive_errors(run, shifted)))
                        checks.append(dict(**grid, start="cycle", moving=True, **shifted.checks))

            native_target = Reference(native, measure, path).history()
            native_run = solve(Mesh(32, measure, 8), native, path, 256)
            native_error = errors(native_run.history, native_target)
            check_displacement(native_run, measure, path, 32, 256, native_error)
            match(native_run.history, 32, 256)
            checks.append(dict(**case, cells_per_w=32, steps=256, start="discrete",
                               moving=False, **native_run.checks))
            comparisons.append(dict(**case, comparison="native_integration", cells_per_w=32,
                                    steps=256, **native_error))
            comparisons.append(dict(**case, comparison="inherited", cells_per_w=0,
                                    steps=0, **errors(target, native_target)))

    refined = [r for r in pairs if r["measure"] == "rotation" and r["steps"] == 256
               and r["cells_per_w"] in (3, 9, 27)]
    for coarse, fine in zip(refined, refined[1:]):
        for key in ("V_m_s", "U_m", "age_s", "friction_J_m2", "exchange_J_m2"):
            assert fine[key] < .01*coarse[key]

    for name, rows in (("histories", histories), ("moments", moments), ("errors", comparisons),
                       ("checks", checks), ("pairs", pairs), ("probes", probes),
                       ("centers", profiles), ("charts", charts)):
        write(folder, name, rows)


if __name__ == "__main__":
    study(Path(sys.argv[1]))
