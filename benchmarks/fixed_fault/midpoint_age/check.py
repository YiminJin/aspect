"""Qualify both mature stage ages against the homogeneous stress and aging ODE."""
import argparse
import csv
from pathlib import Path
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import solve_ivp
from scipy.interpolate import CubicSpline
from scipy.optimize import brentq


# SI coefficients of the shallow velocity-weakening BP3 patch in accelerating.prm.
a, b, f0, v0, dc = .010, .015, .6, 1e-6, .008
sigma, damping, G, eta, width = 5e7, 4624440., 32038120320., 1e26, 2000.
background = 29673129.114004057
quantities = ("stage_shear_Pa", "stage_rate_m_s", "endpoint_age_s")


def resistance(rate, age):
    z = rate/(2*v0) * np.exp((f0+b*np.log(age*v0/dc))/a)
    return sigma*a*np.arcsinh(z) + damping*rate


def speed(shear, age):
    return np.exp(brentq(lambda log_v: resistance(np.exp(log_v), age) - shear,
                         -35., 0., xtol=1e-14))


def reference(max_step):
    # Stress in the (t,n) frame. S=tau_tn and D=(tau_tt-tau_nn)/2.
    def rhs(_, state):
        shear, difference, age = state
        rate = speed(background + shear, age)
        gamma = rate/width
        return [gamma*difference-G/eta*shear-G*gamma,
                -gamma*shear-G/eta*difference, 1-rate*age/dc]

    sol = solve_ivp(rhs, (0, 60), [0., 0., 240.], method="DOP853", rtol=1e-12,
                    atol=[1e-9, 1e-12, 1e-12], max_step=max_step, dense_output=True)
    assert sol.success

    def evaluate(stage_time, end_time):
        shear, _, age = sol.sol(stage_time)
        shear = background+shear
        return np.array([shear, [speed(s, t) for s, t in zip(shear, age)], sol.sol(end_time)[2]])
    return evaluate


def advance(parent, rate, dt):
    return parent*np.exp(-rate*dt/dc)-dc/rate*np.expm1(-rate*dt/dc)


def table(directory, name):
    return np.atleast_1d(np.genfromtxt(directory/"output"/name, delimiter=",", names=True))


def history(directory, closure, dt, ref):
    data = table(directory, "age-patch.csv").reshape(-1, 3)
    np.testing.assert_array_equal(data["vertex"], np.tile([0, 1, 2], (len(data), 1)))
    np.testing.assert_array_equal(data["end_s"][:, 0], np.arange(round(60/dt)+1)*dt)
    accepted = data[1:]
    np.testing.assert_array_equal(accepted["dt_s"], dt)
    end = accepted["end_s"][:, 0]
    rates = accepted["stage_rate_m_s"]
    parent = data["endpoint_age_s"][:-1]
    stage = parent if closure == "incoming" else advance(parent, rates, dt/2)
    np.testing.assert_allclose(accepted["stage_shear_Pa"], resistance(rates, stage), atol=5e-5, rtol=0)
    np.testing.assert_allclose(accepted["endpoint_age_s"], advance(parent, rates, dt), atol=2e-12, rtol=0)
    np.testing.assert_allclose(np.diff(data["slip_m"], axis=0), rates*dt, atol=2e-17, rtol=0)
    expected = ref(end-dt/2, end)
    errors = [np.max(np.abs(accepted[name]-exact[:, None])) for name, exact in zip(quantities, expected)]
    log = (directory/"log").read_text()
    # Newton prints residuals at iteration zero and after every completed global correction.
    iterations = [int(i) for i in re.findall(r"Coupled fault Newton (\d+):", log)]
    retries = iterations.count(0)-len(data)
    assert retries == 0 and iterations
    wall = float(re.findall(r'Total wallclock time elapsed since start\s*\|\s*([.\d]+)s', log)[-1])
    return [closure, dt, len(end), retries, sum(i > 0 for i in iterations), wall, *errors], data


def tangent(directory, dt, data):
    raw = table(directory, "age-tangent.csv")
    # Independent Q8 bulk integral. Integrating chi=1/width across the strip
    # leaves dy. The middle vertex at 350 m lies inside the bulk cell.
    parent = data[1]["endpoint_age_s"]
    trial = data[1]["stage_rate_m_s"] * np.array([.7, 1.02, 1.34])
    mid_age = advance(parent, trial, dt/2)
    knots = np.array([0., 350., 1000.])
    q, weights = np.polynomial.legendre.leggauss(8)
    kappa = .5*dt*G/(1+.5*dt*G/eta)

    def integrated(rates, freeze):
        result = np.zeros(3)
        ages = mid_age if freeze else advance(parent, rates, dt/2)
        for y, w in zip(500*(1+q), 500*weights):
            j = np.searchsorted(knots, y)-1
            xi = (y-knots[j])/(knots[j+1]-knots[j])
            N = np.array([1-xi, xi])
            v = N @ rates[j:j+2]
            result[j:j+2] += w*N*(kappa/width*v+resistance(v, N @ ages[j:j+2]))
        return result

    np.testing.assert_allclose(raw["inverse_error_m_s"], 0., atol=2e-17, rtol=0)
    actions = {}
    for eps in np.unique(raw["epsilon"]):
        group = raw[raw["epsilon"] == eps]
        analytic, centered = (group[name].reshape(3, 3).T for name in ("analytic_Pa_m", "centered_Pa_m"))
        scale = np.max(abs(analytic))
        actions[eps] = np.max(abs(analytic-centered))/scale
    assert actions[1e-4] < 2e-8 and actions[1e-5] < 3e-8
    columns = []
    for freeze in (False, True):
        jac = np.zeros((3, 3))
        for j in range(3):
            dv = np.zeros(3)
            dv[j] = 1e-4*trial[j]
            jac[:, j] = (integrated(trial+dv, freeze)-integrated(trial-dv, freeze))/(2e-4)
        columns.append(np.max(abs(jac-analytic))/scale)
    assert columns[0] < 4e-8 and columns[1] > .005, columns
    matrix = analytic/trial[None, :]
    asymmetry = np.max(abs(matrix-matrix.T))/np.max(abs(matrix))
    assert asymmetry > 1e-5
    return [dt, *[actions[e] for e in (1e-3, 1e-4, 1e-5)], *columns, asymmetry]


def check_controls(runs):
    # The reference lift subtracts plate speed pointwise. On a steady, freely
    # sliding section this leaves the stress at its constant background value.
    balanced = table(runs/"balanced-incoming", "age-patch.csv")
    for key, value, atol in zip(quantities, (31726938.824369974, 1e-9, 8e6), (5e-6, 1e-20, 2e-9)):
        np.testing.assert_allclose(balanced[key], value, rtol=0, atol=atol)
    np.testing.assert_array_equal(table(runs/"balanced-spatial", "age-patch.csv"), balanced)
    for key, atol in zip(quantities, (5e-6, 1e-20, 2e-9)):
        actual = table(runs/"balanced-midpoint", "age-patch.csv")
        np.testing.assert_allclose(actual[key], balanced[key], rtol=0, atol=atol)
    np.testing.assert_array_equal(table(runs/"spatial-h5", "age-patch.csv"),
                                  table(runs/"incoming-h5", "age-patch.csv"))
    old = table(runs/"bp3-incoming", "age-patch.csv")
    spatial = table(runs/"bp3-spatial", "age-patch.csv")
    for key, atol in zip(quantities, (1e-6, 1e-16, 1e-10)):
        np.testing.assert_allclose(old[key], spatial[key], rtol=0, atol=atol)
    # The actual BP3 plugin interpolates log age. These nonuniform ages exercise
    # its two interpolation derivatives in the assembled mature section.
    inclined = table(runs/"bp3-mixed", "age-patch.csv")
    np.testing.assert_array_equal(inclined["endpoint_age_s"][:3], [240, 180, 360])
    assert inclined["end_s"][-1] == 10
    raw = table(runs/"bp3-mixed", "age-tangent.csv")
    last = raw[raw["epsilon"] == 1e-5]
    relative = np.max(abs(last["analytic_Pa_m"]-last["centered_Pa_m"]))/np.max(abs(last["analytic_Pa_m"]))
    assert relative < 3e-8
    np.testing.assert_allclose(raw["inverse_error_m_s"], 0., atol=2e-17, rtol=0)
    print("Inclined BP3 tangent relative error at 1e-5:", relative)


def write(path, header, records):
    with path.open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(header)
        writer.writerows(records)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path)
    parser.add_argument("results", type=Path)
    args = parser.parse_args()
    args.results.mkdir(exist_ok=True, parents=True)
    check_controls(args.runs)
    ref = reference(.5)
    times = np.linspace(0, 60, 241)
    exact = ref(times, times)
    assert exact[1, -1] > 2*exact[1, 0]
    uncertainty = np.max(abs(exact-reference(1.)(times, times)), axis=1)
    assert np.all(uncertainty < [1e-6, 2e-15, 1e-9]), uncertainty
    print("Reference refinement differences (Pa, m/s, s):", uncertainty, "endpoint:", exact[:, -1])
    dts = (10., 5., 2.5, 1.25)
    rows, checks, native_errors = [], [], []
    # Independent of the continuous reference, sample the finest production
    # trajectory at the same midpoint and endpoint clocks as each coarse run.
    fine = table(args.runs/"midpoint-h0.3125", "age-patch.csv")
    fine = fine[(fine["vertex"] == 1) & (fine["step"] > 0)]
    sample_fine = [CubicSpline(fine["end_s"]-(0 if j == 2 else .3125/2), fine[key])
                   for j, key in enumerate(quantities)]
    fig, ax = plt.subplots(2, 3, figsize=(10.8, 6.0), constrained_layout=True)
    for closure, color in (("incoming", "#aa4719"), ("midpoint", "#176a88")):
        subset = []
        for dt in dts:
            directory = args.runs/f"{closure}-h{dt:g}"
            row, data = history(directory, closure, dt, ref)
            subset.append(row)
            times_end = data["end_s"][1:, 0]
            against_fine = [np.max(abs(data[name][1:]-curve(times_end-(0 if j == 2 else dt/2))[:, None]))
                            for j, (name, curve) in enumerate(zip(quantities, sample_fine))]
            assert np.all(abs(np.array(row[-3:])-against_fine) < [1.7, 3.5e-9, .0004])
            native_errors.append([closure, dt, *against_fine])
            if closure == "midpoint":
                checks.append(tangent(directory, dt, data))
            if dt == 5:
                stage = data["end_s"][1:, 0]-dt/2
                for panel, name, scale in zip(ax[0], quantities, (1e-6, 1e3, 1)):
                    panel.plot(data["end_s"][1:, 0] if name == quantities[2] else stage,
                               data[name][1:, 0]*scale, "o", ms=3.7, color=color, label=closure.capitalize())
        err = np.array([r[-3:] for r in subset])
        order = np.log2(err[-2]/err[-1])
        print(closure, "last refinement orders:", order)
        assert min(order) > (1.8 if closure == "midpoint" else .8)
        if closure == "midpoint":
            assert np.all(err < np.array([r[-3:] for r in rows]))
        for panel, values in zip(ax[1], err.T):
            panel.loglog(dts, values, "o-", ms=4, color=color, label=closure.capitalize())
        rows.extend(subset)
    for j, (title, unit, scale) in enumerate(zip(("Shear traction", "Slip rate", "Endpoint age"),
                                                 ("MPa", "mm/s", "s"), (1e-6, 1e3, 1))):
        ax[0, j].plot(times, scale*exact[j], color="#262b30", lw=1.4, zorder=1, label="Refined ODE")
        ax[0, j].set(xlabel="Physical time (s)", ylabel=f"{title} ({unit})")
        ax[1, j].set(xlabel="Timestep (s)", ylabel=f"Maximum error ({('Pa','m/s','s')[j]})",
                     xticks=dts, xticklabels=[f"{dt:g}" for dt in dts])
        ax[1, j].minorticks_off()
        for panel in ax[:, j]:
            panel.grid(True, alpha=.23)
    ax[0, 2].legend(frameon=False)
    fig.savefig(args.results/"transient.png", dpi=160)
    plt.close(fig)
    for closure, dt in (("incoming", .3125), ("incoming", .078125), ("midpoint", .3125)):
        row, _ = history(args.runs/f"{closure}-h{dt:g}", closure, dt, ref)
        rows.append(row)
    # Check homogeneous mesh and solver substitution against the same trajectory.
    control = table(args.runs/"midpoint-h5", "age-patch.csv")
    for case in ("midpoint-picard", "midpoint-refined-r2"):
        other = table(args.runs/case, "age-patch.csv")
        np.testing.assert_array_equal(other["end_s"], control["end_s"])
        defects = [np.max(abs(other[name]-control[name])) for name in quantities]
        assert np.all(np.array(defects) < [1e-4, 2e-13, 1e-7]), (case, defects)
        print(case, "maximum differences (Pa, m/s, s):", defects)
    write(args.results/"native-reference.csv", ["closure", "dt_s", "max_shear_difference_Pa",
                                                "max_rate_difference_m_s", "max_age_difference_s"], native_errors)
    write(args.results/"refinement.csv", ["closure", "dt_s", "accepted_steps", "retries", "Newton_corrections_incl_init",
                                         "wall_s", "max_shear_error_Pa", "max_rate_error_m_s", "max_age_error_s"], rows)
    write(args.results/"tangent.csv", ["dt_s", "FD_1e-3", "FD_1e-4", "FD_1e-5", "independent_Q8",
                                      "omit_age_derivative", "relative_asymmetry"], checks)


if __name__ == "__main__":
    main()
