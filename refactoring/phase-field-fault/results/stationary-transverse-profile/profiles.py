"""Analytical moments, weighted intact estimates and traces on the same field."""
from pathlib import Path
import sys
import numpy as np
from numpy.polynomial.legendre import legvander
from mechanics import (F0, beta4, evaluate, fraction, gauss, k, magnitude, moderate,
                       orders, peak, table, w)
from transient import amplitudes, read, sites


def phase(F):
    """Positive root of m phi(1+phi) = H(1-phi)^2, including H=0."""
    H = F/(1-F)
    return 2*H/(magnitude+2*H+np.sqrt(magnitude**2+8*magnitude*H))


def characteristics():
    x, weights = gauss(96)
    xi = 2*x-1
    assert abs(fraction("phase", np.array(0.))-F0) < 1.e-15
    rows = []
    for name in [*orders, "phase"]:
        F = fraction(name, xi)
        H = F/(1-F)
        phi = phase(F)
        assert peak(magnitude*phi*(1+phi)/(1-phi)**2-H) < 1.e-14
        if name == "phase":
            assert peak(phi-.25*(1-xi**2)**2) < 1.e-14
        if name == "control":
            assert peak(F-F0*15/128*(1-xi**2)**2*(165*xi**4+22*xi**2+5)) < 1.e-14
        assert min(F)>0 and max(F)<1 and peak(fraction(name, np.array([-1.01, 1.01]))) == 0
        shape = weights*F/(weights@F)
        second = shape@xi**2
        fourth = shape@xi**4
        if name != "phase":
            assert abs(weights@F-F0) < 1.e-14
            assert abs(second-(1/7 if name=="taper" else 1/3)) < 1.e-14
            assert abs(fourth-{"flat":1/5, "taper":1/21, "control":15/91}[name]) < 1.e-14
        # The field is specified as stress G gamma in MPa.
        assert abs(shape@np.full_like(xi, 19.)-19) < 2.e-14
        assert abs(shape@(19+7*xi)-19) < 2.e-14
        assert abs(shape@(19+7*xi+3*xi**2)-(19+3*second)) < 2.e-14
        maximal = np.sqrt((11+np.sqrt(176))/55) if name == "control" else 0.
        maximum_F = float(fraction(name, np.array(maximal)))
        upper = k*w*(weights@H)
        assert .7*upper < 1
        rows.append(dict(profile=name, width_m=w, peak_F=maximum_F, peak_phi=phase(maximum_F),
                         peak_r_m=maximal*w/2, mean_F=weights@F, mean_phi=weights@phi,
                         weighted_xi2=second, weighted_xi4=fourth, weighted_r2_m2=second*(w/2)**2,
                         c_um_MPa=k*w*(weights@F), upper_um_MPa=upper, demand=.7*upper,
                         prestress_peak_microstrain=k*95*maximum_F/(1-maximum_F),
                         initial_cohesive_J_m=.5*.75*95**2*upper))
    return rows


def trace(n, order, g, r):
    """Recover the two radial polynomial traces at r. Average only for a curvature estimate."""
    nodes = gauss(order)[0]
    basis = np.polynomial.polynomial.polyvander(nodes, 2)
    x = n*(r+w/2)
    values = []
    for side in (-1, 1):
        cell = int(np.floor(x+side*1.e-10))
        interp = np.array([1., x-cell, (x-cell)**2])@np.linalg.pinv(basis)
        values.append(g[:, cell*order:(cell+1)*order]@interp)
    return np.mean(values, axis=0)


def sample(root, n, label, scale, col):
    """Use a common Q8 per radial cell to resolve all intact shear moments."""
    scale_factor = amplitudes(root, label)[col]
    holder = read(root, n, "control", label)
    fine = (evaluate(n, sites, 1)+evaluate(n, sites, -1))*.5
    stress = fine@holder.shear[:, :, col]*(beta4*scale_factor/k)
    xi = 2*holder.r/w
    basis = legvander(xi, 8)
    coeff = stress@((holder.dr/w)[:, None]*basis)*(2*np.arange(9)+1)
    center = trace(n, 8, stress, 0.)
    curvature = []
    for delta in (w/4, w/8):
        curvature.append((trace(n, 8, stress, delta)+trace(n, 8, stress, -delta)-2*center)/delta**2)
    locked, intact = {}, {}
    for name in orders:
        response = read(root, n, name, label)
        factor = beta4*scale_factor
        locked[name] = fine@response.J[:, col]*factor
        intact[name] = fine@response.intact[:, col]*factor
        exact = stress@(holder.dr*fraction(name, xi))/(w*F0)
        assert peak(intact[name]-exact) < 1.e-10
    rows, readings = [], []
    grid = np.isclose(sites/.005, np.round(sites/.005))
    sets = dict(patch=grid & (abs(sites)<=.1), left=sites==-.025, right=sites==.025,
                outer=grid & (abs(sites)>.1) & (abs(sites)<.325), tips=grid & (abs(sites)>=.325))
    for name in orders:
        predicted = -2*coeff[:, 2]/7 if name=="taper" else np.zeros(len(sites))
        remainder = dict(flat=np.zeros(len(sites)), taper=coeff[:, 4]/21,
                         control=-2*coeff[:, 4]/13+5*coeff[:, 8]/221)[name]
        diff = intact[name]-intact["flat"]
        assert peak(predicted+remainder-diff) < 2.e-10
        taylor = [-w*w*value/42 if name=="taper" else np.zeros(len(sites)) for value in curvature]
        for zone, mask in sets.items():
            def mean(values):
                return np.mean(values[mask])
            change = locked[name]-locked["flat"]
            rows.append(dict(n=n, scale_m=scale, profile=name, zone=zone, labels=int(mask.sum()),
                intact_MPa=mean(intact[name]), locked_MPa=mean(locked[name]),
                weight_MPa=mean(diff), redistribution_MPa=mean(change-diff),
                second_mode_MPa=mean(predicted), higher_MPa=mean(remainder),
                Taylor_w4_MPa=mean(taylor[0]), Taylor_w8_MPa=mean(taylor[1]),
                remainder_w8_MPa=mean(diff-taylor[1]), max_remainder_w8_MPa=peak((diff-taylor[1])[mask])))
        if n == 96 and scale == .08:
            for s, initial, result in zip(sites[grid], intact[name][grid], locked[name][grid]):
                readings.append(dict(profile=name, s_m=s, intact_MPa=initial, locked_MPa=result))
    return rows, readings


if __name__ == "__main__":
    root = Path(sys.argv[1])
    table(root/"profiles.csv", characteristics())
    rows, lines = [], []
    for n in [32, 48, 64, 96, 128]:
        for col, scale in enumerate(moderate):
            if col and n not in (64, 96):
                continue
            result, points = sample(root, n, "moderate" if col else "base", scale, col)
            rows.extend(result)
            lines.extend(points)
    table(root/"weighting.csv", rows)
    table(root/"elastic.csv", lines)
