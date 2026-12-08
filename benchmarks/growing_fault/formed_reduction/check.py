#!/usr/bin/env python3
"""Independent measures of the two formed-fault trajectories, in SI units."""
import argparse
import csv
from pathlib import Path

import numpy as np
from scipy.optimize import brentq

G, ETA, DC, PRESSURE = 100., 20., .2, 2.
H = 4. * .2 * (1. + .2) / (1. - .2)**2


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    with path.open() as stream:
        rows = list(csv.DictReader(stream))
    result = {key: np.array([row[key] for row in rows], dtype=str if key == "cell" else float)
              for key in rows[0]}
    require(all(np.isfinite(v).all() for k, v in result.items() if k != "cell"), f"Nonfinite data in {path}")
    return result


def close(actual, expected, tolerance, message):
    np.testing.assert_allclose(actual, expected, atol=tolerance, rtol=0, err_msg=message)


def rsf(rate, age):
    return PRESSURE * .15 * np.arcsinh(rate/.2 * np.exp((.3+.02*np.log(age*.1/DC))/.15)) + 5.*rate


def next_age(rate, age, dt, slip_distance=DC):
    x = np.abs(rate) * dt / slip_distance
    integral = np.ones_like(x)
    np.divide(-np.expm1(-x), x, out=integral, where=x != 0.)
    return age*np.exp(-x) + dt*integral


def mean(points, field):
    return points["area"] @ points[field]


def line_rule(labels, parent):
    # Gauss integration on each material segment. The horizontal trace has
    # length 1 m and the full-normal slip weight integrates to 1 per station.
    # The uniform-parameter RSF law interpolates accepted vertex age linearly.
    q, w = np.polynomial.legendre.leggauss(12)
    t = .5*(q+1)
    x, age, slip, rate = labels[:, 1], labels[:, 3], labels[:, 4], labels[:, 5]
    stage_age = (1-t)*parent[:-1, 3, None] + t*parent[1:, 3, None]
    v = (1-t)*rate[:-1,None]+t*rate[1:,None]
    weights = np.diff(x)[:, None]*w/2
    resistance = rsf(v, stage_age)
    return (np.trapezoid(rate, x), np.trapezoid(slip, x), np.trapezoid(age, x),
            np.sum(resistance*weights), np.sum(resistance*v*weights))


def load_frame(directory, step):
    return read(directory / f"accepted-{step:04}.csv")


def uniform_prediction(dt, initial_rate):
    # First ordinary step on the uniform one-metre section. The incoming
    # velocity is simple shear and the incoming stress is uniform, so the
    # transport action vanishes. Rotation only affects the mature xy mode
    # at this first step; the growing stress normal entries start equal.
    h = dt/2
    b = 1/(1+h*G/ETA)
    rotated_shear = 8*np.cos(dt*(initial_rate-.01))
    mature = brentq(lambda v: (1+h*G/ETA)*rsf(v,10) - rotated_shear - h*G*(.01-v), 0., 2.)
    growing = brentq(lambda v: rsf(v,next_age(v,10,h)) + G*b*h*(1+1/H)*v - b*(8+G*h*.01),
                     0., 2.)
    return mature, growing, G*b*h*growing/H


def measure(directory):
    mature, growing = directory / "mature", directory / "growing"
    require("Coupled mature fault Newton" in (directory / "mature.log").read_text(), "Mature Newton entry missing")
    require("Coupled midpoint fault" in (directory / "growing.log").read_text(), "Growing midpoint entry missing")
    case = directory.name.split("-")[0]
    m0, g0 = load_frame(mature, 0), load_frame(growing, 0)
    for key in m0:
        if key == "cell":
            np.testing.assert_array_equal(m0[key], g0[key])
        else:
            close(m0[key], g0[key], 1.e-10, "accepted parent "+key)
    close(m0["area"].sum(), 1., 2e-14, "area")
    close(m0["xx"], 4., 2e-14, "initial xx")
    close(m0["yy"], 4., 2e-14, "initial yy")
    close(m0["xy"], 0. if case=="relax" else 8., 3e-14, "initial xy")
    profile = .2 if case=="uniform" else .2*np.maximum(0,1-np.abs(m0["y"]-.5)/.25)**2
    close(m0["phase"], profile, 3e-14, "initial AT1 profile")
    previous_m = np.loadtxt(mature / "fault-labels-00000.txt")
    previous_g = read(growing / "sections-0000.csv")
    previous_native = read(growing / "points-0000-r0.csv")
    close(previous_native["Axy"], 0., 0., "initial recoverable strain")
    close(previous_m[:,3], 10., 0., "mature initial age")
    close(previous_g["age"], 10., 0., "growing initial age")
    close(previous_m[:,4], 0., 0., "mature initial slip")
    close(previous_g["slip"], 0., 0., "growing initial slip")
    statistics = np.loadtxt(mature / "statistics")
    previous_time = 0.
    result = []
    count = len(list(growing.glob("balance-*.csv")))
    require(count > 0 and count + 1 == len(list(mature.glob("accepted-*.csv"))), "Unmatched physical clocks")
    for step in range(1, count+1):
        ledger = read(growing / f"balance-{step:04}.csv")
        time = ledger["time"].item()
        dt = time-previous_time
        close(statistics[step,:3], [step,time,dt], 7e-14, "mature and growing accepted clocks")
        mp, gp = load_frame(mature,step), load_frame(growing,step)
        native = read(growing / f"points-{step:04}-r0.csv")
        pressure = read(growing / f"friction-pressure-{step:04}.csv")
        close(pressure["compression"], 2., 0., "physical compression")
        for fields in (mp,gp):
            close(fields["phase"], m0["phase"], 5e-12, "fixed FE phase")
        ml = np.loadtxt(mature / f"fault-labels-{step:05}.txt")
        gl = read(growing / f"sections-{step:04}.csv")
        close(ml[:,:3], previous_m[:,:3], 0., "fixed mature vertices")
        close(gl["formed"], 1., 0., "formed in first assembly, retained thereafter")
        close(gl["beta"], 0., 0., "fixed growing orientation")
        close(gl["ds"], .25, 2e-15, "fixed strip length")
        close(ml[:,3], next_age(ml[:,5], previous_m[:,3], dt), 3e-13, "mature accepted age")
        close(gl["age"], next_age(gl["V"],previous_g["age"],dt), 3e-13, "growing accepted age")
        close(ml[:,4], previous_m[:,4]+dt*ml[:,5], 3e-14, "mature accepted slip")
        close(gl["slip"], previous_g["slip"]+dt*gl["V"], 3e-14, "growing accepted slip")
        mature_measures = line_rule(ml,previous_m)
        # Integrate f V H/I in the bulk independently of the 1-D friction power.
        # Evaluate I with a high-order normal rule split at every AT1 support edge
        # and the central cusp. Unit friction and pressure are constant along y.
        phi = mp["phase"]
        excess_compliance = 4.*phi*(1+phi)/(1-phi)**2
        if case=="uniform":
            normal_integral = H
        else:
            ray, weights = np.polynomial.legendre.leggauss(48)
            half_ridge_phase = .2*((1+ray)/2)**2
            normal_integral = .25 * weights @ (4*half_ridge_phase*(1+half_ridge_phase)/(1-half_ridge_phase)**2)
        bulk_rate = np.interp(mp["x"], ml[:,1], ml[:,5])
        bulk_age = np.interp(mp["x"], previous_m[:,1], previous_m[:,3])
        bulk_power = mp["area"] @ (excess_compliance/normal_integral * rsf(bulk_rate,bulk_age)*bulk_rate)
        close(bulk_power, mature_measures[4], 2e-10, "mature bulk/line friction power")
        mid_resistance = rsf(gl["V"],next_age(gl["V"],previous_g["age"],dt/2))
        close(gl["force"],mid_resistance, 3e-11, "signed root resistance")
        weights = gl["ds"]
        rate, slip, age, force = (weights @ gl[name] for name in ("V","slip","age","force"))
        power = weights @ (gl["force"]*gl["V"])
        close(power*dt, ledger["Df"], 2e-12, "line frictional work")
        np.testing.assert_array_equal(native["cell"], previous_native["cell"])
        np.testing.assert_array_equal(native["q"], previous_native["q"])
        native_slip = native["signed_shear"] - previous_native["signed_shear"]
        strip = native["section"].astype(int)
        native_rate = np.bincount(strip, weights=native["weight"]*native_slip/dt)/weights
        close(native_rate, gl["V"], 6e-11, "strip speed from native slip")
        close(native["weight"] @ (native_slip*gl["force"][strip]), power*dt,
              3e-12, "friction work from persistent native histories")
        close(mean(gp,"xy"), native["weight"] @ native["tauxy"], 2e-10, "published stress projection")
        mwork = float((mature / f"work-{step:04}.txt").read_text())
        gwork = float((growing / f"work-{step:04}.txt").read_text())
        # Eliminate the rotated incoming shear between the midpoint Maxwell
        # equation and tau_end = 2*tau_mid - T. The (y,0) test measures the
        # integral of tau_mid; the accepted DG projection preserves the moment.
        h = dt/2
        slip_rate = mp["area"] @ (excess_compliance/normal_integral * bulk_rate)
        close((1-h*G/ETA)*mwork + h*G*(2*mean(mp,"exy")-slip_rate), mean(mp,"xy"),
              3e-10, "accepted shear from unconstrained mature midpoint action")
        incoming = read(growing / f"incoming-{step:04}.csv")
        close(incoming["formed"], 4., 0., "every strip formed before momentum assembly")
        close(incoming["eligible"], 0., 0., "no direction searches")
        close(gwork, (incoming["stress_xy_Pa_m2"]+mean(gp,"xy"))/2,
              2e-8, "unconstrained midpoint momentum on the transported parent")
        if case=="uniform":
            ending_shear = native["weight"] @ (2*native["Axy"])
            storage_traction = G/(2*H) * (incoming["cohesive_shear_m2"] + ending_shear)
            close(gwork-force, storage_traction, 4e-10, "cohesive traction on formed fixed phase")
            if step>1:
                require(incoming["cohesive_shear_m2"].item() > 0., "Formed parent lost its recoverable shear")
        if step==1 and case=="uniform":
            mv, gv, excess = uniform_prediction(dt, previous_m[:,5].mean())
            close(ml[:,5], mv, 4e-10, "independent mature midpoint solution")
            close(gl["V"], gv, 4e-10, "independent cohesive midpoint solution")
            close(gwork-force, excess, 4e-10, "finite recoverable shear traction")
            close(mwork-mature_measures[3], 0., 5e-10, "mature section traction")
            close(native["Axy"]*2*G/(2*H), excess, 5e-9, "midpoint cohesive shear")
        if step>1 and case=="ridge":
            require(np.ptp(ml[:,5]) > .04 and np.ptp(gl["V"]) > .001, "Missing along-fault perturbation")
        if case=="relax":
            mask = mp["phase"] == 0.
            require(0 < np.count_nonzero(mask) < len(mask), "Intact rock missing from relaxation fixture")
            prediction = 4*(1-h*G/ETA)/(1+h*G/ETA)
            for p in (mp, gp):
                for key in ("exx","exy","eyy"):
                    close(p[key], 0., 3.e-9, "rigid translation")
                close(p["xx"][mask], prediction, 2e-8, "intact zero-gradient relaxation")
        for route, points, values, work, span, cohesive in (
            ("mature",mp,mature_measures,mwork,np.ptp(ml[:,5]),0.),
            ("growing",gp,(rate,slip,age,force,power),gwork,np.ptp(gl["V"]),ledger["cohesive"].item())
        ):
            v, s, a, f, power = values
            result.append(dict(case=directory.name,step=step,time_s=time,route=route,
                               mean_rate_m_s=v,rate_span_m_s=span,mean_slip_m=s,mean_age_s=a,
                               assembled_shear_work_Pa_m2=work,mean_xx_Pa=mean(points,"xx"),
                               mean_xy_Pa=mean(points,"xy"),resistance_Pa=f,
                               friction_power_W_m=power,cohesive_energy_J_m=cohesive))
        previous_m, previous_g, previous_native, previous_time = ml, gl, native, time
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs",type=Path)
    parser.add_argument("csv",type=Path)
    parser.add_argument("--reference", type=Path, help="compare with transport-on measurements")
    args=parser.parse_args()
    cases = {*(f"uniform-{n}" for n in (1,2,4,8)), *(f"ridge-{n}" for n in (4,8,16)),
             *(f"relax-{n}" for n in (1,2,4))}
    paths = sorted(path for path in args.runs.iterdir() if path.is_dir())
    require({path.name for path in paths} == cases, "Expected four time, three space and three relaxation pairs")
    rows = [row for path in paths for row in measure(path)]
    require(len(rows) == 78, "Expected 39 matched physical clocks")
    if args.reference:
        with args.reference.open() as stream:
            baseline=list(csv.DictReader(stream))
        require(len(rows)==len(baseline), "Missing reference records")
        for row, old in zip(rows,baseline):
            for key in row:
                if key in ("case","route","step"):
                    require(str(row[key])==old[key], "Mismatched case or accepted clock")
                else:
                    close(row[key],float(old[key]),2e-8, str((row["case"],row["step"],key)))
    with args.csv.open("w") as stream:
        w=csv.DictWriter(stream,fieldnames=list(rows[0]),lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    print(f"{len(rows)} accepted-route records checked; {args.csv}")


if __name__ == "__main__":
    main()
