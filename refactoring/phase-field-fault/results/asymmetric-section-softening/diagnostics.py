"""Checks at fixed material positions and independent limits of the section formulas."""
from math import pi

import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.integrate import quad

from problem import duration, modulus, profile, radius, samples, start, weights, width, write
from displacement import Equilibrium, Fields, Mesh
from radial import Annulus
from reference import negative_power, rotation_rate


def projection(folder):
    """Separate inherited differences from reconstruction at fixed U, travel and age."""
    records = []
    for measure, exponent in weights.items():
        previous = Annulus(width/.1, exponent, 32)
        for source in ("cycle", "discrete"):
            parent = start(measure, source)
            if measure == "rotation" and source == "cycle":
                assert abs(parent["motion_m"]*1.e6-95.6940335732) < 5.e-11
                assert abs(parent["slip_m"]*1.e6-2.2548210845) < 5.e-11
                assert abs(parent["age_s"]-.1050583827) < 5.e-11
                assert abs(parent["V_m_s"]*1.e6-79.93345) < 5.e-6
            for n in (3, 9, 27, 32):
                if source == "discrete" and n != 32:
                    continue
                section = Equilibrium(Mesh(n, measure, 8 if n == 32 else 9), "fixed", 0.)
                fields = Fields(section, parent["motion_m"], parent["slip_m"])
                state = fields.observation(0., parent["slip_m"], parent["travel_m"], parent["age_s"], 0., 0.)
                if source == "cycle":
                    T = parent["T_Pa"]/section.J**2
                    shear = section.H*(T-section.k*parent["f_Pa"]/section.J)/modulus
                else:
                    loads = [parent["T_Pa"], parent["f_Pa"]]
                    assert np.max(abs(section.x.ravel()-(previous.r-radius)/width)) < 1.e-14
                    T = (previous.stress @ loads).reshape(section.J.shape)
                    shear = (previous.shear @ loads).reshape(section.J.shape)
                row = dict(measure=measure, source=source, cells_per_w=n, Y_m=parent["motion_m"],
                           U_m=state["U_m"], travel_m=state["travel_m"], age_s=state["age_s"],
                           V_m_s=parent["V_m_s"], T_Pa=parent["T_Pa"], f_Pa=parent["f_Pa"],
                           dV_m_s=state["V_m_s"]-parent["V_m_s"], df_Pa=fields.f-parent["f_Pa"],
                           dT_Pa=fields.T-parent["T_Pa"], stress_Pa=np.max(abs(fields.stress-T)),
                           shear=np.max(abs(fields.shear-shear)),
                           bulk_J_m2=fields.bulk-parent["bulk_J_m"]/(2*pi*radius),
                           spring_J_m2=fields.cohesive-parent["spring_J_m"]/(2*pi*radius))
                records.append(row)
                if n >= 27:
                    assert abs(row["df_Pa"]) < .001 and abs(row["dV_m_s"]) < 1.e-13
                    assert max(abs(row[k]) for k in ("bulk_J_m2", "spring_J_m2")) < 1.e-7
                    assert row["stress_Pa"] < 500 and row["shear"] < 2.e-9
                if source == "discrete":
                    assert row["stress_Pa"] < .001 and row["shear"] < 1.e-13
    write(folder, "starts", records)


def straight_limit(folder, row):
    """Hold U and V fixed at the annular mid-hold values. Use a local linear path in U."""
    x, w = leggauss(32)
    probes = np.array([-.5, .5])
    records = []
    for epsilon in (.1, .05, .025, .0125, 0.):
        def shear(ds):
            H, _ = profile("asymmetric", x, .5+ds)
            C = width/modulus * (w @ (H/(1+epsilon*x)**3))
            local, _ = profile("asymmetric", probes, .5+ds)
            slip = row["U_m"]+ds*duration*row["V_m_s"]
            return local*slip/(modulus*C*(1+epsilon*probes)**2)

        rate = rotation_rate(row, probes, "asymmetric", epsilon)
        ds = 1.e-5
        difference = (shear(ds)-shear(-ds))/(2*ds*duration)
        assert np.max(abs(difference-rate)) < 1.e-9 and rate[0] < 0 < rate[1]
        records.append(dict(epsilon=epsilon, inner_s=rate[0], outer_s=rate[1],
                            inner_fd_s=difference[0], outer_fd_s=difference[1]))
    write(folder, "straight", records)


def translation():
    """A rigid translation along Cartesian x, evaluated at theta = pi/2."""
    velocity = .001
    x, w = leggauss(16)
    r = radius+2*width*x
    # Here v_theta = -velocity, partial_theta v_r = -velocity and D = 0.
    scaled_wall = -velocity*radius*(1/(radius+2*width)-1/(radius-2*width))
    correction = radius*2*width*(w @ (-velocity/r**2))
    assert scaled_wall > .0004 and abs(scaled_wall+correction) < 1.e-17


def reference_probe(path, ref):
    """Check sign, power and a moving-length diagnostic against the continuous solution."""
    row = ref.sample(.5)
    x = np.array([-.5, .5])
    rate = rotation_rate(row, x, path)
    local = row["f_Pa"]*rate/(1+width*x/radius)**2
    negative, edge = negative_power(row, path)
    negative_work, uncertainty = quad(lambda s: duration*negative_power(ref.sample(s), path)[0],
                                      0., 1., epsabs=1.e-10, epsrel=1.e-10)
    assert uncertainty < 1.e-9
    drift = 0.
    if path == "asymmetric":
        assert abs(row["V_m_s"]*1.e6-91.28143) < 5.e-6
        assert np.max(abs(rate-[-.08026, .08753])) < 5.e-6
        assert abs(ref.sample(1.)["centroid_m"]*1.e6-68.0272) < .00005
        drift = width*.075/duration/(7*1.025**2)*row["U_m"]/radius
        assert abs(drift*1.e6-46.03) < .005
        assert negative < 0 and negative_work < 0 and -1 < edge < 0
    elif path == "uniform":
        assert np.max(abs(rate-[.005288, .004329])) < 5.e-7
    z, w = leggauss(16)
    for t in ref.history():
        speeds = rotation_rate(t, z, path)
        assert abs(width*(w @ (speeds/(1+width*z/radius)))-t["V_m_s"]) < 1.e-16
        assert abs((ref.Y-t["U_m"])/ref.bulk-t["T_Pa"]) < 1.e-6
        assert abs(t["T_Pa"]-t["U_m"]/t["C_m_Pa"]-t["f_Pa"]) < 1.e-6
    return dict(path=path, cells_per_w=0, steps=0, V_m_s=row["V_m_s"], max_q_error_s=0.,
                inner_s=rate[0], outer_s=rate[1], inner_W_m3=local[0], outer_W_m3=local[1],
                net_W_m2=row["f_Pa"]*row["V_m_s"], negative_W_m2=negative, negative_J_m2=negative_work,
                drift_m_s=drift, apparent_m_s=(1+row["centroid_m"]/radius)*row["V_m_s"]+drift)


def numerical_probe(path, run, n, steps, ref, reference, profile_rows):
    """Centered local increments at 25 µs. Odd meshes put both probes inside cells."""
    field = run.fields[samples//2]
    section = field.section
    x = section.x
    band = abs(x) < 1
    expected = rotation_rate(ref.sample(.5), x[band], path)
    rate_error = np.max(abs(run.rates[band]-expected))
    assert np.max(abs(run.rates[~band])) == 0
    power = field.f*run.rates/section.J**2
    selected = np.abs(abs(x)-.5) < 1.e-13
    assert np.sum(selected) == 2
    inner, outer = run.rates[selected]
    left, right = power[selected]
    signed = np.sum(section.area*power)
    negative = np.sum(section.area*np.minimum(power, 0.))
    if n == 27 and steps == 256:
        assert rate_error < 3.e-6
        assert (inner < 0.) == (path == "asymmetric") and outer > 0.
        assert abs(signed-reference["net_W_m2"]) < .01
        assert abs(negative-reference["negative_W_m2"]) < 2.
        assert abs(run.checks["negative_J_m2"]-reference["negative_J_m2"]) < 1.e-4
        assert max(abs(inner-reference["inner_s"]), abs(outer-reference["outer_s"])) < 2.e-6
        assert abs(run.checks["drift_m_s"]-reference["drift_m_s"]) < 1.1e-9
        assert abs(run.checks["apparent_m_s"]-reference["apparent_m_s"]) < 1.1e-9
        # Cell centers for plotting. The checks above use all quadrature points.
        for z, q in zip(x[n:3*n, 4], run.rates[n:3*n, 4]):
            profile_rows.append(dict(path=path, x=z, q_s=q))
    return dict(path=path, cells_per_w=n, steps=steps, V_m_s=run.history[samples//2]["V_m_s"],
                max_q_error_s=rate_error,
                inner_s=inner, outer_s=outer, inner_W_m3=left, outer_W_m3=right,
                net_W_m2=signed, negative_W_m2=negative, negative_J_m2=run.checks["negative_J_m2"],
                drift_m_s=run.checks["drift_m_s"], apparent_m_s=run.checks["apparent_m_s"])


def passive_errors(first, shifted):
    """Compare material histories on common clocks, including local fields."""
    result = {}
    for name in ("stress", "shear", "H", "x"):
        def values(field):
            if name in ("H", "x"):
                return getattr(field.section, name)
            return getattr(field, name)
        result[name] = max(np.max(abs(values(a)-values(b))) for a, b in zip(first.fields, shifted.fields))
    result["q_s"] = np.max(abs(first.rates-shifted.rates))
    assert result["stress"] < 1.e-5 and result["shear"] < 1.e-14
    assert max(result["H"], result["x"]) < 1.e-13 and result["q_s"] < 1.e-9
    return result
