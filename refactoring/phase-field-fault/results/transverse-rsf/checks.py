"""Analytical, independent nonlinear and deliberately incorrect controls."""
import importlib.util
from pathlib import Path
import sys

import numpy as np
from scipy.integrate import quad

from experiment import write
from profiles import (G, Column, columns, compliance, length, lookup, obstacle, peak,
                      profile_integral, stationary_profile)
from sliding import (Dc, a, audit, b, balance, direct, friction, integrate, mu0,
                     pressure, radiation, reference_speed, speed, year)


def slopes():
    age = Dc/speed
    X = speed/(2*reference_speed)*np.exp((mu0+b*np.log(age*reference_speed/Dc))/a)
    factor = X/np.hypot(1., X)
    A, B = direct*factor + radiation*speed, b*pressure*factor
    for step in (1.e-3, 1.e-4, 1.e-5):
        plus, minus = np.exp(step), np.exp(-step)
        dV = (friction(speed*plus, age) - friction(speed*minus, age))/(2*step)
        dt = (friction(speed, age*plus) - friction(speed, age*minus))/(2*step)
        print("log slope defects (Pa)", step, dV-A, dt-B)
        assert max(abs(dV-A), abs(dt-B)) < .001
    return A, B


def two_layers(reference):
    A, B = slopes()
    critical = (B-A)/Dc
    print("A B (Pa), Kc (Pa/m), e-fold (yr)", A, B, critical, Dc/speed/year/(B/A-1))
    assert abs(critical-reference.Kc) < 1.e-6
    times = np.linspace(0., 8., 801)*year
    rows = []
    for ratio in (0., .5, 1., 2.):
        k = ratio*critical
        column = Column("two", np.array([-1., 1.]), np.ones(2), np.full(2, .5), np.full(2, k))

        def rhs(y, z):
            change, _ = balance(np.array([y, -y]), k*Dc/direct*np.array([z, -z]),
                                column.weights, speed)
            x = (change[0]-change[1])/2
            return np.array([-y-x, x])

        step = 1.e-6
        jacobian = np.column_stack([(rhs(*d)-rhs(*(-d)))/(2*step) for d in step*np.eye(2)])
        spectrum = np.poly(jacobian)
        expected = [1., (A-B+k*Dc)/A, k*Dc/A]
        assert np.max(abs(spectrum-expected)) < 1.e-9
        sol = integrate(column, times, 1.e-6, .1, 1.e-11, method="RK45")
        audit(column, sol)
        x = (sol.rate[:, 0]-sol.rate[:, 1])/(2*speed)
        inverse = integrate(column, times, -1.e-6)
        unperturbed = integrate(column, times, 0.)
        assert np.max(abs(sol.rate - inverse.rate[:, ::-1]))/speed < 1.e-8
        assert np.max(abs(unperturbed.rate-speed)) == 0.
        t, coarse = reference.integrate(k)
        _, fine = reference.integrate(k, stepsize=.05)
        assert np.max(abs(times/year-t)) < 1.e-12
        oracle_error = max(abs(fine-coarse))
        discrepancy = max(abs(x-fine))
        print("K/Kc, reference step change, discrepancy, x(8)", ratio, oracle_error, discrepancy, x[-1])
        assert max(discrepancy, oracle_error) < (1.e-8 if ratio == 0 else 1.e-11)
        if ratio == 0:
            assert abs(np.log(x[100]/x[0])-(B/A-1)*speed*year/Dc) < 1.e-7
        if ratio == 2:
            assert abs(x[-1]) < 5.e-10
        for i in range(0, len(t), 5):
            rows.append(dict(K_over_Kc=ratio, year=t[i], half_difference=x[i], reference=fine[i],
                             age_1_s=sol.age[i, 0], age_2_s=sol.age[i, 1], slip_1_m=sol.slip[i, 0],
                             slip_2_m=sol.slip[i, 1]))
    write("two_layers.csv", rows)


def geometry():
    profile = stationary_profile()
    direct_I = 2*quad(lambda z: compliance(profile(z)), 0., profile.x[-1], epsrel=1.e-8)[0]
    print("normal quadrature I (m), table relative error", direct_I, lookup(peak)/direct_I-1)
    assert abs(direct_I/profile_integral(peak)-1) < 2.e-8
    # Point obstacle at z=0. On the free interval the exact even solution
    # is cosh((1-|z|)/ell)/cosh(1/ell), with ell fixed under refinement.
    errors = []
    for n in (8, 16, 32, 64):
        z = np.arange(-n, n+1)/n
        core = obstacle((z == 0).astype(float), 1/n, n**2/2)
        errors.append(max(abs(core-np.cosh(1-abs(z))/np.cosh(1))))
        assert max(abs(core-1)) > .3
        assert np.all(np.diff(1+2*z, n=2) == 0.)
    print("obstacle Linf", errors)
    assert min(np.array(errors[:-1])/errors[1:]) > 3.9
    # A one-metre proxy slip. Separate Γ sampling from the mixture.
    for n in (16, 32, 64, 128):
        for offset in (0., .5):
            fei = list(columns(n, offset))[-1]
            print("n, offset, Gamma, W", n, offset, fei.width@fei.gamma, fei.weights.sum())
            assert fei.weights.sum() < .97 and abs(fei.width@fei.gamma-1) < .003
            zeta = .01
            matrix = 35.e6
            interface = matrix - G*fei.gamma*zeta
            shear = fei.g*matrix + (1-fei.g)*interface
            assert max(abs((shear-interface)/zeta-fei.stiffness)) < 2.e-6
            assert abs(fei.width@((matrix-shear)/G) - zeta*fei.weights.sum()) < 1.e-14
            assert max(abs((matrix-interface)/zeta-fei.stiffness)) > 50.e6


def sensitivity():
    """Separate a missed peak from a spatially varying continuation."""
    rows = []
    for offset in (0., .5):
        for n in (16, 32, 64, 128, 256):
            for extent, ratio in sorted({(10, 1.e6), (10, 1.e6*(n/32)**2), (5, 1.e6)}):
                column = list(columns(n, offset, extent, ratio))[2]
                h = 2*length/n
                damage = stationary_profile()(abs(column.position))
                integral = sum(compliance(damage))*h
                rows.append(dict(n=n, offset=offset, half_extent_m=extent*2*length,
                                 diffusion_ratio=ratio, sampled_peak=max(damage),
                                 sampling_only=integral/lookup(peak),
                                 missed_peak=integral/lookup(max(damage)),
                                 extended=sum(column.weights)))
    write("normalization.csv", rows)
    # Freeze the old restoring coefficient across the band. A nonunit
    # W alone cannot break equality in this unseeded homogeneous stack.
    column = list(columns(64, .5))[2]
    column.stiffness.fill(G/profile_integral(peak))
    solution = integrate(column, np.linspace(0., 32., 33)*year, 0.)
    assert np.ptp(solution.rate) == 0 and np.ptp(solution.age) == 0
    assert abs(solution.rate[-1, 0]*sum(column.weights)/speed-1) < 1.e-14
    # Independent continuum quadrature of the canonical Fei profile.
    def density(r):
        d = (1-r)**2
        m = 3*1.e5/(8*400*(1.e6**2/(2*G)))
        g = (1-d)**2/((1-d)**2 + m*d*(1+20*d))
        return 3*d*(1-g)
    print("continuous mixture measure", quad(density, 0., 1., epsabs=1.e-13, epsrel=1.e-13)[0])


if __name__ == "__main__":
    # The supplied shooting calculation is only used as an oracle here.
    path = Path(sys.argv[1])
    spec = importlib.util.spec_from_file_location("oracle", path)
    oracle = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(oracle)
    two_layers(oracle)
    geometry()
    sensitivity()
