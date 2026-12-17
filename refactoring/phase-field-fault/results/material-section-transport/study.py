"""Compare parcel characteristics with a conservative fixed-section calculation."""
import csv
from pathlib import Path
import sys

import numpy as np

from characteristics import (Reference, age0, clocks, length, modulus,
                             period, source_amplitude, source_rate, tilt)
from controls import carriage, zero_tilt
from transport import solve


def write(folder, name, rows):
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / (name+".csv")).open("w", newline="") as stream:
        table = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
        table.writeheader()
        table.writerows(rows)


def derivative(function, step):
    return (8*(function(step)-function(-step))-(function(2*step)-function(-2*step)))/(12*step)


def audit_fluxes(ref, case):
    """Differentiate the two inventories and face fluxes separately on smooth data."""
    d = ref.layer
    s = length*np.arange(64)/64
    refined = Reference(case["shape"], ref.sign, ref.strength, 48)
    rows = []
    for i in range(clocks+1):
        t = period*i/clocks
        M, E, shear_flux, energy_flux = ref.cut(s, t)
        other = refined.cut(s, t)
        rate = source_rate(t, ref.strength)
        speed = ref.K*rate
        a = ref.shear(s, t)
        # Follow every labelled material line using dZ, including parcels
        # that are now sampled by different current normal cuts.
        current_s = s[:, None]+tilt(t)*d.z
        material = ref.samples(current_s, t, d) @ d.line
        assert np.max(abs(material-ref.K*source_amplitude(t, ref.strength))) < 1.e-18
        work = (modulus*a/d.H*(rate*d.h)) @ d.area
        total, physical, storage, _ = ref.totals(t)
        assert abs(d.span*M.mean()-total) < 1.e-18
        assert abs(d.span*np.mean(a @ d.area)-physical) < 1.e-18
        assert abs(d.span*E.mean()-storage) < 1.e-12
        slope = derivative(lambda delta: np.array(ref.cut(s, t+delta)[:2]), period/8192)
        gradient = derivative(lambda delta: np.array(ref.cut(s+delta, t)[2:]), length/8192)
        defect = slope+gradient-[np.full_like(s, speed), work]
        # Omit the metric on the annulus as an isolated diagnostic.
        unweighted = d.area/d.J
        wrong_M = a @ unweighted
        wrong_F = (modulus*a**2/(2*d.H)*np.cos(2*np.pi*t/period)*d.z) @ unweighted
        rows.append(dict(**case, t_s=t, material_m=material[0], current_m=M[0],
                         apparent_m_s=slope[0, 0], V_m_s=speed,
                         M_flux_m2_s=shear_flux[8], E_flux_W_m=energy_flux[8],
                         M_divergence_m_s=gradient[0, 0], E_divergence_W_m2=gradient[1, 0],
                         power_W_m2=work[0], M_defect_m_s=np.max(abs(defect[0])),
                         E_defect_W_m2=np.max(abs(defect[1])),
                         wrong_M_m=np.max(abs(wrong_M-M)), wrong_FE_W_m=np.max(abs(wrong_F-energy_flux)),
                         quad_M_m=np.max(abs(M-other[0])), quad_E_J_m2=np.max(abs(E-other[1]))))
        assert np.max(abs(defect[0])) < 1.e-16 and np.max(abs(defect[1])) < 1.e-9
        assert np.max(abs(M-other[0])) < 1.e-18 and np.max(abs(E-other[1])) < 1.e-11
    if case["shape"] == "circle":
        assert max(r["wrong_M_m"] for r in rows) > 1.e-7
        assert max(r["wrong_FE_W_m"] for r in rows) > .001
    return rows


def check(run, path, ref):
    assert run["M_balance_m"] < 1.e-17 and run["E_balance_J_m2"] < 1.e-11
    assert run["global_balance_J_m"] < 1.e-11 and run["gap_residual_J_m3"] < 1.e-9
    assert run["V_m_s"] < 1.e-15 and run["final_slip_m"] < 1.e-17
    if ref.strength == 0:
        assert run["final_travel_m"] < 1.e-16 and run["age_s"] < 1.e-10
        travel, age = ref.false_clock()
        assert abs(run["wrong_travel_m"]-travel) < 2.e-8
        assert abs(run["wrong_age_s"]-age) < .02
    else:
        # A filter that suppresses all M changes would miss each of these tests.
        mid = path[clocks//2]
        assert mid["numerical_slip_m"]*ref.strength > 0
        assert mid["work_J_m"] > .01 and run["final_travel_m"] > 1.e-6
        assert run["final_age_s"] < age0(0.)+period-1.
        assert abs(run["final_work_J_m"]) < 1.e-12


def study(folder):
    write(folder, "carriage", [carriage(True), carriage(False)])
    write(folder, "zero_tilt", zero_tilt("flat")+zero_tilt("circle"))
    cases = [("flat", 1, 0.), ("flat", -1, 0.), ("flat", 1, 1.e-4), ("flat", 1, -5.e-5),
             ("circle", 1, 0.), ("circle", -1, 0.), ("circle", 1, 1.e-4)]
    runs, histories, fluxes, negatives, endpoints = [], [], [], [], []
    for shape, sign, strength in cases:
        case = dict(shape=shape, sign=sign, source=strength)
        ref = Reference(shape, sign, strength)
        fluxes.extend(audit_fluxes(ref, case))
        # Separate space, time and transverse quadrature on the driven examples.
        schedule = [(n, n, 12) for n in (32, 64, 128, 256)]
        if strength == 1.e-4:
            schedule.extend([(n, 256, 12) for n in (32, 64, 128)])
            schedule.extend([(128, n, 12) for n in (64, 512)])
            schedule.extend([(256, 256, order) for order in (6, 24)])
        previous = None
        for cells, steps, order in schedule:
            config = dict(**case, cells=cells, steps=steps, order=order)
            run, path, first_negative = solve(ref, shape, cells, steps, order)
            check(run, path, ref)
            runs.append(dict(**config, **run))
            if first_negative:
                negatives.append(dict(**config, **first_negative))
            if cells != steps or order != 12:
                continue
            if previous:
                for key in ("M_m", "E_J_m2", "flux_m2_s", "energy_flux_W_m", "stored_balance_W_m2"):
                    assert 3 < previous[key]/run[key] < 5, (config, key)
                if strength:
                    for key in ("slip_m", "travel_m", "age_s", "work_J_m"):
                        assert 3.8 < previous[key]/run[key] < 4.2, (config, key)
            previous = run
            if cells == 256:
                assert run["M_m"] < 1.e-10 and run["E_J_m2"] < 5.e-4
                assert run["return_shear"] < 1.e-10 and run["storage_balance_J_m"] < 2.e-6
                assert run["travel_m"] < 1.e-10 and run["age_s"] < 5.e-5
                histories.extend(dict(**case, **row) for row in path)
                mid, final = path[clocks//2], path[-1]
                wrong = ref.false_clock() if strength == 0. else ("", "")
                endpoints.append(dict(**case, peak_slip_m=mid["slip_m"], peak_work_J_m=mid["exact_work_J_m"],
                                      travel_m=final["travel_m"], age_s=final["age_s"],
                                      false_travel_m=wrong[0], false_age_s=wrong[1],
                                      energy_J_m=final["exact_total_J_m"]))

    for name, rows in (("refinement", runs), ("history", histories), ("flux", fluxes),
                       ("first_negative", negatives), ("endpoints", endpoints)):
        write(folder, name, rows)
    print("Transport and source balance checks passed.")
    print("Auxiliary energy positivity failed in", len(negatives), "runs. See first_negative.csv.")


if __name__ == "__main__":
    study(Path(sys.argv[1]))
