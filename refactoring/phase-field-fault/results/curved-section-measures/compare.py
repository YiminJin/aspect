"""Separate the effects of changing time, mesh, measure and reference tolerance."""
from math import asinh
from pathlib import Path
import sys

from radial import Annulus
from sections import bulk_compliance, continuum, powers, ratios, width, write
from sliding import compression, continuous, damping, integrate, laws, samples, velocity_scale


def errors(first, second):
    """Maximum absolute difference over all 65 common physical clocks."""
    for a, b in zip(first, second, strict=True):
        assert a["t_s"] == b["t_s"] and a["motion_m"] == b["motion_m"]
    fields = ("slip_m", "travel_m", "age_s", "torque_N", "friction_J_m",
              "bulk_J_m", "spring_J_m", "wall_J_m", "V_m_s", "f_Pa")
    return {k: max(abs(x[k]-y[k]) for x, y in zip(first, second)) for k in fields}


def budget(row):
    return abs(row["wall_J_m"]-row["bulk_J_m"]-row["spring_J_m"]-row["friction_J_m"])


def check_path(history, direct):
    assert max(row["V_m_s"] for row in history) > 0 > min(row["V_m_s"] for row in history)
    for row in history:
        assert row["age_s"] > 0 and row["f_Pa"]*row["V_m_s"] >= 0
        assert row["travel_m"]+1.e-18 >= abs(row["slip_m"])
        velocity = row["V_m_s"]
        resistance = compression*direct*asinh(velocity/velocity_scale(row["age_s"], direct))
        assert abs(resistance+damping*velocity-row["f_Pa"]) < 1.e-6


def arithmetic(folder):
    """Reproduce sensitivity of the wall work to rounding and radial quadrature."""
    rows = []
    for radius in (width/.1, .1):
        for order in (8, 12):
            for corrected in (False, True):
                mesh = Annulus(radius, -1, 32, order, corrected)
                history, _, checks = integrate(mesh, laws["weak"], 512)
                rows.append(dict(radius_m=radius, order=order, corrected=corrected,
                                 slip_m=history[-1]["slip_m"], **checks))
    write(folder, "arithmetic", rows)


def study(folder):
    references, tolerance, paths, discrete = [], [], [], []
    comparisons, checks, spatial = [], [], []
    pulses = []
    for law, direct in laws.items():
        for epsilon in ratios:
            radius = width/epsilon
            for label, power in powers.items():
                case = dict(law=law, epsilon=epsilon, measure=label)
                response = continuum(radius, power)
                loose, first, up = continuous(radius, response, direct, 2.e-10)
                stride = 8 if epsilon == .1 and law == "weak" else 1
                full, switch, back = continuous(radius, response, direct, 2.e-12, samples*stride)
                if stride > 1:
                    pulses.extend(dict(measure=label, t_s=r["t_s"], V_m_s=r["V_m_s"], travel_m=r["travel_m"])
                                  for r in full)
                target = full[::stride]
                check_path(target, direct)
                assert max(map(budget, target)) < 1.e-9
                tolerance.append(dict(**case, switch_s=abs(switch-first),
                                      return_s=abs(back-up) if back else "", **errors(loose, target)))
                end = target[-1]
                references.append(dict(**case, **end, switch_s=switch, return_s=back,
                                       fault_arc_m=end["motion_m"]-bulk_compliance(radius)*end["T_Pa"],
                                       max_defect_J_m=max(map(budget, target))))
                if epsilon != .1:
                    continue
                paths.extend(dict(**case, **row) for row in target)

                # One bracketed velocity solve per step, with the same physical
                # wall displacements for every section definition and mesh.
                coarse = {}
                previous = None
                counts = {8: (512,), 16: (512, 4096), 32: (512, 1024, 2048, 4096)}
                for n, steps_per_cycle in counts.items():
                    mesh = Annulus(radius, power, n)
                    for steps in steps_per_cycle:
                        run = dict(**case, cells_per_w=n, steps=steps)
                        path, turn, work = integrate(mesh, direct, steps)
                        check_path(path, direct)
                        assert work["residual_m"] < 1.e-15 and work["local_slip_m"] < 1.e-15
                        assert work["transfer_J_m"] < 1.e-9 and work["step_defect_J_m"] < 1.e-9
                        assert work["balance_J_m"] < 1.e-9
                        assert work["max_strain"] < .005 and work["max_step_Dc"] < .25
                        checks.append(dict(**run, corrected=True, **work))
                        difference = errors(path, target)
                        comparisons.append(dict(**run, switch_s=abs(turn-switch), **difference))
                        if n == 16:
                            coarse[steps] = path
                        if n == 32 and steps in coarse:
                            spatial.append(dict(**case, steps=steps, **errors(coarse[steps], path)))
                        if n == 32:
                            if previous:
                                # Common-clock errors should fall at second order.
                                for key, error in difference.items():
                                    assert 3.5 < previous[key]/error < 4.5, (case, steps, key)
                            previous = difference
                    if n == 32:
                        discrete.extend(dict(**case, **row) for row in path)
                for n in (8, 16, 32):
                    original = Annulus(radius, power, n, refine=False)
                    _, _, work = integrate(original, direct, 512)
                    checks.append(dict(**case, cells_per_w=n, steps=512, corrected=False, **work))
    write(folder, "reference", references)
    write(folder, "tolerance", tolerance)
    write(folder, "cycle", paths)
    write(folder, "pulses", pulses)
    write(folder, "discrete", discrete)
    write(folder, "time_errors", comparisons)
    write(folder, "mesh_errors", spatial)
    write(folder, "balance", checks)


if __name__ == "__main__":
    study(Path(sys.argv[1]))
    arithmetic(Path(sys.argv[1]))
