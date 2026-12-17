"""Kinematic controls. The prescribed shears here are not equilibrium histories."""
from math import asinh, exp, expm1, fsum, pi
from pathlib import Path
import sys

import numpy as np
from numpy.polynomial import Polynomial
from numpy.polynomial.legendre import leggauss

from sections import distance, height, powers, ratios, width, write
from sliding import compression, damping, laws, velocity_scale


xpoly = Polynomial([0., 1.])
symmetric = (1-xpoly**2)**2
odd = xpoly*(1-xpoly**2)
profiles = {"symmetric": symmetric, "biased": symmetric*(1+.75*xpoly),
            "odd": odd, "near": odd+1.e-9*symmetric}


def exact_rate(poly, epsilon, p):
    """Polynomial moments with the geometric series for the reciprocal."""
    def moment(j):
        return fsum(2*c/(n+j+1) for n, c in enumerate(poly.coef) if (n+j) % 2 == 0)

    if p == -1:
        return fsum((-epsilon)**j * moment(j) for j in range(32))
    return moment(0) + p*epsilon*moment(1)


def rates(folder):
    summary, convergence = [], []
    for epsilon in (0., *ratios):
        for name, poly in profiles.items():
            # L1 from the antiderivative, split at all interior real zeros.
            cuts = [-1., *sorted(z.real for z in poly.roots() if z.imag == 0 and abs(z) < 1), 1.]
            scale = sum(abs(np.diff(poly.integ()(np.array(cuts)))))
            exact = [exact_rate(poly, epsilon, p) for p in powers.values()]
            summary.append(dict(epsilon=epsilon, profile=name, L1=scale, **dict(zip(powers, exact))))
            for order in (2, 4, 6, 8, 12, 20):
                x, weights = leggauss(order)
                J = 1 + epsilon*x
                q = poly(x)  # q0 = 1/s
                errors = {}
                for (label, p), value in zip(powers.items(), exact):
                    transfer = weights * J**p
                    rate = transfer @ q
                    errors[label] = abs(rate-value)/scale
                    if order == 20:
                        assert errors[label] < 1.e-13
                convergence.append(dict(epsilon=epsilon, profile=name, order=order, **errors))
            if name == "odd" and epsilon == .1:
                assert np.max(np.abs(np.array(exact)-[0., .02666667, -.02678159])) < 5.e-9
    write(folder, "rates", summary)
    write(folder, "quadrature", convergence)


def virtual_work(folder):
    """Test arbitrary radial virtual directions on unequally spaced sectors."""
    x, weights = leggauss(12)
    radius = 10*width
    r = radius + width*x
    angular_widths = np.array([.6, 1.7, 2*pi-2.3])
    ds = radius*angular_widths
    area = np.outer(angular_widths, r*width*weights)
    forces = np.array([58., -47., 23.])*1.e6
    psi = np.array([odd(x), profiles["biased"](x), np.sin(3*x+.1)])
    results = []
    for name, p in powers.items():
        B = np.kron(np.eye(len(ds)), (r/radius)**p * width*weights)
        line = (forces*ds) @ (B @ psi.ravel())
        transpose = (B.T @ (forces*ds)).reshape(area.shape) / area
        returned = np.outer(forces, (r/radius)**(p-1))
        local = np.sum(area*returned*psi)
        scale = np.sum(area*np.abs(returned*psi))
        wrong = np.sum(area*forces[:, None]*psi)
        error = np.max(abs(transpose-returned))
        assert error < 5.e-8 and abs(local-line) < 2.e-15*scale
        if name == "rotation":
            assert abs(wrong-line) > .01*scale
        results.append(dict(measure=name, line_W_m=line, local_W_m=local, scale_W_m=scale,
                            transpose_Pa=error, uniform_return_W_m=wrong, wrong_scaled=(wrong-line)/scale))
    write(folder, "virtual_work", results)


def geometry(folder):
    """Keep the radial points, material fields and walls fixed in all cases."""
    x, weights = leggauss(16)
    radius = 10*width
    r, dr = radius + width*x, width*weights
    q = profiles["biased"](x)
    total = 58.e6*(radius/r)**2
    # Constant angular velocity, and a separate nonuniform rotation.
    omega = 3.2
    assert np.max(abs(omega - (r*omega)/r)) < 1.e-15
    # Omega = omega + .4 x + .3 x^2. Differentiate its velocity polynomial.
    velocity = (radius+width*xpoly)*(omega+.4*xpoly+.3*xpoly**2)
    shear = velocity.deriv()(x)/width - velocity(x)/r
    assert np.max(abs(shear-r*(.4+.6*x)/width)) < 1.e-14
    bulk_angle = dr @ ((shear-q)/r)
    fault_angle = dr @ (q/r)
    assert abs(bulk_angle + fault_angle - .8) < 1.e-14

    rows = []
    def fixed_age_force(rate):
        direct = laws["weak"]
        return compression*direct*asinh(rate/velocity_scale(1., direct)) + damping*rate

    for label, p in powers.items():
        original_rate = dr @ ((r/radius)**p*q)
        f_local = fixed_age_force(original_rate)*(r/radius)**(p-1)
        for change, zero, length in (("base", radius, radius),
                                     ("origin", radius+.37*width, radius),
                                     ("radius", radius, 1.05*radius)):
            z = r-zero
            J = (z+zero)/length
            # Infer both reference tractions from fixed local physical fields.
            f = float(np.mean(f_local*J**(1-p)))
            stress = float(np.mean(total*J**2))
            rate = dr @ (J**p*q)
            dt = 50.e-6
            slip_fraction = dt*abs(rate)/distance
            age = exp(-slip_fraction) - dt*expm1(-slip_fraction)/slip_fraction
            torque = 2*pi*length**2*stress
            power = 2*pi*length*f*rate
            mismatch = fixed_age_force(rate)-f
            assert np.allclose(f*J**(p-1), f_local, rtol=1.e-14)
            assert np.allclose(stress/J**2, total, rtol=1.e-14)
            assert abs(power-2*pi*(dr @ (r*f_local*q))) < 1.e-9
            values = np.array([rate, f, stress, torque, power, age])
            if change == "base":
                assert abs(mismatch) < 1.e-6
                original = values
            elif change == "origin":
                assert abs(mismatch) < 1.e-6
                np.testing.assert_allclose(values, original, rtol=2.e-15, atol=0.)
            else:
                assert abs(mismatch) > 1.e4
                factors = [1.05**(-p), 1.05**(p-1), 1.05**-2, 1., 1.]
                np.testing.assert_allclose(values[:5], original[:5]*factors, rtol=2.e-15)
            rows.append(dict(measure=label, change=change, reference_m=length, zero_m=zero,
                             fault_rad_s=fault_angle, bulk_rad_s=bulk_angle, V_m_s=rate, f_Pa=f,
                             T_ref_Pa=stress, torque_N=torque, power_W_m=power, age_after_s=age,
                             rsf_minus_required_Pa=mismatch))
    write(folder, "radius", rows)


def strip(folder):
    """Integrate over a complete straight cut. Mark the material point z=0."""
    x, weights = leggauss(8)
    rows = []
    for name, origin, center, growth in (("base", 0., 0., 0.), ("origin", .37, 0., 0.),
                                         ("translation", 0., .5, 0.), ("growth", 0., 0., .4)):
        # Coordinates are in units of w. The profile is zero outside its support.
        points = x + center - origin
        local = points - (center-origin)
        assert np.max(abs(points+origin)) < 2.
        profile = height*symmetric*(1+.5*xpoly+growth*(1+xpoly))
        H = profile(local)
        integral = width*(weights @ H)
        centroid = width*weights @ (H*(points+origin))/(weights @ H)
        marker = profile(-center)
        # Translate a single-sense rate profile with the band.
        rate = width*(weights @ (H*(1-.2*local)))
        exact = height*width*(16/15)*(1+growth-.2*(.5+growth)/7)
        assert abs(rate-exact) < 1.e-15
        rows.append(dict(change=name, integral_m=integral, centroid_m=centroid,
                         H_at_zero=marker, V_m_s=rate))
    base, origin, shift, growth = rows
    for key in ("integral_m", "centroid_m", "H_at_zero", "V_m_s"):
        assert abs(base[key]-origin[key]) < 2.e-15
    assert abs(shift["integral_m"]-base["integral_m"]) < 1.e-15
    assert abs(shift["V_m_s"]-base["V_m_s"]) < 1.e-15
    assert abs(shift["centroid_m"]-base["centroid_m"]-.5*width) < 1.e-15
    assert shift["H_at_zero"] != base["H_at_zero"]
    assert growth["integral_m"] > base["integral_m"] and growth["centroid_m"] > base["centroid_m"]
    write(folder, "straight", rows)


if __name__ == "__main__":
    output = Path(sys.argv[1])
    rates(output)
    virtual_work(output)
    geometry(output)
    strip(output)
